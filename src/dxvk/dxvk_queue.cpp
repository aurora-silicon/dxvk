#include "dxvk_device.h"
#include "dxvk_queue.h"

namespace dxvk {
  
  DxvkSubmissionQueue::DxvkSubmissionQueue(DxvkDevice* device, const DxvkQueueCallback& callback)
  : m_device        (device),
    m_checkpoints   (device->getCheckpointBuffer()),
    m_callback      (callback) {
    auto vk = m_device->vkd();

    VkSemaphoreTypeCreateInfo semaphoreType = { VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO };
    semaphoreType.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;

    VkSemaphoreCreateInfo semaphoreInfo = { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &semaphoreType };

    VkResult vrGraphics = vk->vkCreateSemaphore(vk->device(), &semaphoreInfo, nullptr, &m_semaphores.graphics);
    VkResult vrTransfer = vk->vkCreateSemaphore(vk->device(), &semaphoreInfo, nullptr, &m_semaphores.transfer);

    if (vrGraphics || vrTransfer) {
      throw DxvkError(str::format("Failed to create timeline semaphores: ",
        vrGraphics > vrTransfer ? vrGraphics : vrTransfer));
    }

    // Start threads only when everything else is initialized
    m_submitThread = dxvk::thread([this] () { submitCmdLists(); });
    m_finishThread = dxvk::thread([this] () { finishCmdLists(); });
  }
  
  
  DxvkSubmissionQueue::~DxvkSubmissionQueue() {
    auto vk = m_device->vkd();

    { std::unique_lock<dxvk::mutex> lock(m_mutex);
      m_stopped.store(true);
    }

    m_appendCond.notify_all();
    m_submitCond.notify_all();

    m_submitThread.join();
    m_finishThread.join();

    vk->vkDestroySemaphore(vk->device(), m_semaphores.graphics, nullptr);
    vk->vkDestroySemaphore(vk->device(), m_semaphores.transfer, nullptr);
  }
  
  
  void DxvkSubmissionQueue::submit(
          DxvkSubmitInfo            submitInfo,
          uint64_t                  submissionId) {
    std::unique_lock<dxvk::mutex> lock(m_mutex);

    m_finishCond.wait(lock, [this] {
      return m_submitQueue.size() + m_finishQueue.size() + m_callerActive <= MaxNumQueuedCommandBuffers;
    });

    DxvkSubmitEntry entry = { };
    entry.timeline = submissionId;
    entry.submit = std::move(submitInfo);

    std::unique_lock queueLock(m_mutexQueue, std::defer_lock);
    if (entry.submit.callerSubmission && !m_callback
     && !m_callerActive && m_submitQueue.empty() && m_lastError.load() == VK_SUCCESS && !m_stopped.load()
     && entry.submit.cmdList->canSubmitInline() && !m_externalQueueHeld.load() && queueLock.try_lock()) {
      // Count the caller reservation until it is handed to the completion worker.
      m_callerActive = true;
      lock.unlock();
      processEntry(std::move(entry), std::move(queueLock));
      return;
    }

    m_submitQueue.push(std::move(entry));
    m_appendCond.notify_all();
  }


  void DxvkSubmissionQueue::present(
          DxvkPresentInfo           presentInfo) {
    std::unique_lock<dxvk::mutex> lock(m_mutex);

    DxvkSubmitEntry entry = { };
    entry.present = std::move(presentInfo);

    m_submitQueue.push(std::move(entry));
    m_appendCond.notify_all();
  }


  void DxvkSubmissionQueue::synchronizeSubmission(uint64_t submissionId) {
    m_submitTimeline.wait(submissionId);
  }


  void DxvkSubmissionQueue::synchronize() {
    std::unique_lock<dxvk::mutex> lock(m_mutex);

    m_submitCond.wait(lock, [this] {
      return !m_callerActive && m_submitQueue.empty();
    });
  }


  void DxvkSubmissionQueue::waitForIdle() {
    std::unique_lock<dxvk::mutex> lock(m_mutex);

    m_submitCond.wait(lock, [this] {
      return !m_callerActive && m_submitQueue.empty();
    });

    m_finishCond.wait(lock, [this] {
      return m_finishQueue.empty();
    });
  }


  void DxvkSubmissionQueue::lockDeviceQueue() {
    m_mutexQueue.lock();
    m_externalQueueHeld.store(true);

    if (m_callback)
      m_callback(true);
  }


  void DxvkSubmissionQueue::unlockDeviceQueue() {
    if (m_callback)
      m_callback(false);

    m_externalQueueHeld.store(false);
    m_mutexQueue.unlock();
  }


  void DxvkSubmissionQueue::setSubmissionTimeout(uint64_t timeout) {
    std::unique_lock<dxvk::mutex> lock(m_mutex);
    m_submissionTimeout = timeout;
  }


  VkResult DxvkSubmissionQueue::recordError(VkResult status) {
    VkResult expected = m_lastError.load();

    while (expected != VK_ERROR_DEVICE_LOST && expected != status) {
      if (m_lastError.compare_exchange_weak(expected, status))
        return expected;
    }

    return expected;
  }


  void DxvkSubmissionQueue::submitCmdLists() {
    env::setThreadName("dxvk-submit");
    this_thread::set_latency_critical();

    while (!m_stopped.load()) {
      DxvkSubmitEntry entry;

      { std::unique_lock<dxvk::mutex> lock(m_mutex);

        m_appendCond.wait(lock, [this] {
          return m_stopped.load() || (!m_callerActive && !m_submitQueue.empty());
        });

        if (m_stopped.load())
          return;

        entry = std::move(m_submitQueue.front());
      }

      processEntry(std::move(entry), std::unique_lock(m_mutexQueue, std::defer_lock));
    }
  }


  void DxvkSubmissionQueue::processEntry(
          DxvkSubmitEntry entry, std::unique_lock<dxvk::mutex> queueLock) {
    const bool fromCaller = queueLock.owns_lock();
    VkResult recording = entry.submit.cmdList
      ? entry.submit.cmdList->prepareForSubmit() : VK_SUCCESS;
    VkResult status = m_lastError.load();
    if (status == VK_SUCCESS || recording == VK_ERROR_DEVICE_LOST)
      status = recording;

    // A failed list cannot signal its semaphores. Retire dependent lists
    // and presents without enqueuing waits that can never complete.
    if (status == VK_SUCCESS) {
      if (!queueLock.owns_lock())
        queueLock.lock();

      if (m_callback)
        m_callback(true);

      if (entry.submit.cmdList != nullptr) {
        status = entry.submit.cmdList->submit(
          m_semaphores, m_timelines);
        entry.timelines = m_timelines;
      } else if (entry.present.presenter != nullptr) {
        status = entry.present.presenter->presentImage(entry.present.frameId,
          entry.present.latencyFrameId, entry.present.rects.size(),
          entry.present.rects.data());
      }

      if (m_callback)
        m_callback(false);

      if (status != VK_SUCCESS && status != VK_ERROR_DEVICE_LOST && entry.submit.cmdList) {
        auto vk = m_device->vkd();
        if (vk->vkDeviceWaitIdle(vk->device()) != VK_SUCCESS)
          status = VK_ERROR_DEVICE_LOST;
      }
    } else if (entry.present.presenter != nullptr) {
      entry.present.presenter->abortPresent(entry.present.frameId);
    }
    if (queueLock.owns_lock())
      queueLock.unlock();

    bool isFatalError = status != VK_SUCCESS &&
      (!entry.present.presenter || status == VK_ERROR_DEVICE_LOST);

    if (isFatalError) {
      VkResult prevError = recordError(status);

      if (prevError != status) {
        Logger::err(str::format("DxvkSubmissionQueue: Command submission failed: ", status));

        if (status == VK_ERROR_DEVICE_LOST && m_checkpoints)
          m_checkpoints->printHangInfo();
      }
    }

    // Publish a fatal error before waking waitForSubmission callers.
    if (entry.timeline)
      m_submitTimeline.signal(entry.timeline);

    entry.result = status;

    // The allocator has a single maintenance deadline. The reserved queue head
    // keeps it exclusive until this entry is forwarded and retired.
    m_device->m_objects.memoryManager().performTimedTasks();

    // Always forward to the queue thread so tracked resources are released,
    // queued signals and frame latency fences fire, and waiters unblock.
    { std::lock_guard lock(m_mutex);
      m_finishQueue.push(std::move(entry));

      if (fromCaller) {
        m_callerActive = false;
        if (m_stopped.load() || !m_submitQueue.empty())
          m_appendCond.notify_all();
      } else {
        m_submitQueue.pop();
      }
      m_submitCond.notify_all();
    }
  }
  
  
  void DxvkSubmissionQueue::finishCmdLists() {
    env::setThreadName("dxvk-queue");
    this_thread::set_latency_critical();

    auto vk = m_device->vkd();

    while (!m_stopped.load()) {
      std::unique_lock<dxvk::mutex> lock(m_mutex);
      uint64_t submissionTimeout = m_submissionTimeout;

      if (m_finishQueue.empty()) {
        auto t0 = dxvk::high_resolution_clock::now();

        m_submitCond.wait(lock, [this] {
          return m_stopped.load() || !m_finishQueue.empty();
        });

        auto t1 = dxvk::high_resolution_clock::now();
        m_gpuIdle += std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
      }

      if (m_stopped.load())
        return;
      
      DxvkSubmitEntry entry = std::move(m_finishQueue.front());
      lock.unlock();
      
      if (entry.submit.cmdList != nullptr) {
        VkResult status = m_lastError.load();

        if (status != VK_ERROR_DEVICE_LOST) {
          if (entry.result == VK_SUCCESS) {
            std::array<VkSemaphore, 2> semaphores = { m_semaphores.graphics, m_semaphores.transfer };
            std::array<uint64_t, 2> timelines = { entry.timelines.graphics, entry.timelines.transfer };

            VkSemaphoreWaitInfo waitInfo = { VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
            waitInfo.semaphoreCount = semaphores.size();
            waitInfo.pSemaphores = semaphores.data();
            waitInfo.pValues = timelines.data();

            // Treat a timeout here as DEVICE_LOST. Sometimes we just don't get
            // DEVICE_LOST from the driver for some reason.
            status = vk->vkWaitSemaphores(vk->device(), &waitInfo, submissionTimeout);

            if (status == VK_TIMEOUT) {
              Logger::err("DxvkSubmissionQueue: Timeout occured, GPU likely hung.");
              status = VK_ERROR_DEVICE_LOST;
            }
          } else {
            status = entry.result;
          }
        }

        if (status != VK_SUCCESS) {
          VkResult prevError = recordError(status);

          if (status == VK_ERROR_DEVICE_LOST) {
            if (prevError != VK_ERROR_DEVICE_LOST && m_checkpoints)
              m_checkpoints->printHangInfo();
          } else if (entry.result == VK_SUCCESS) {
            lockDeviceQueue();
            VkResult idleStatus = vk->vkDeviceWaitIdle(vk->device());
            unlockDeviceQueue();

            if (idleStatus == VK_ERROR_DEVICE_LOST)
              recordError(idleStatus);
          }
        }
      } else if (entry.present.presenter != nullptr) {
        // Signal the frame and then immediately destroy the reference.
        // This is necessary since the front-end may want to explicitly
        // destroy the presenter object. 
        entry.present.presenter->signalFrame(entry.present.frameId);
        entry.present.presenter = nullptr;
      }

      // Release resources and signal events, then immediately wake
      // up any thread that's currently waiting on a resource in
      // order to reduce delays as much as possible.
      if (entry.submit.cmdList != nullptr)
        entry.submit.cmdList->notifyObjects();

      lock.lock();
      m_finishQueue.pop();
      m_finishCond.notify_all();
      lock.unlock();

      // Free the command list and associated objects now
      if (entry.submit.cmdList != nullptr) {
        entry.submit.cmdList->reset();
        m_device->recycleCommandList(entry.submit.cmdList);
      }
    }
  }
  
}
