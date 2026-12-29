#include <atomic>

#include "thread.h"
#include "util_likely.h"

#ifdef _WIN32

namespace dxvk {

  namespace {

    struct DxvkThreadPowerThrottlingState {
      ULONG version;
      ULONG controlMask;
      ULONG stateMask;
    };

    constexpr int   DxvkThreadPowerThrottling             = 3;
    constexpr ULONG DxvkThreadPowerThrottlingVersion      = 1;
    constexpr ULONG DxvkThreadPowerThrottlingExecSpeed    = 0x1;

    using PFN_DxvkSetThreadInformation = BOOL (WINAPI *)(HANDLE, int, LPVOID, DWORD);

    void setThreadPowerThrottling(HANDLE handle, ULONG controlMask, ULONG stateMask) {
      if (!handle)
        return;

      const DWORD savedError = ::GetLastError();

      static const PFN_DxvkSetThreadInformation pfnSetThreadInformation = []() -> PFN_DxvkSetThreadInformation {
        HMODULE kernel32 = ::GetModuleHandleW(L"kernel32.dll");
        if (!kernel32)
          return nullptr;
        return reinterpret_cast<PFN_DxvkSetThreadInformation>(
          reinterpret_cast<void (*)()>(::GetProcAddress(kernel32, "SetThreadInformation")));
      }();

      if (pfnSetThreadInformation) {
        DxvkThreadPowerThrottlingState state = {
          DxvkThreadPowerThrottlingVersion,
          controlMask,
          stateMask,
        };
        pfnSetThreadInformation(handle, DxvkThreadPowerThrottling, &state, sizeof(state));
      }

      ::SetLastError(savedError);
    }

  }


  thread::thread(ThreadProc&& proc)
  : m_data(new ThreadData(std::move(proc))) {
    m_data->handle = ::CreateThread(nullptr, 0x100000,
      thread::threadProc, m_data, STACK_SIZE_PARAM_IS_A_RESERVATION,
      &m_data->id);

    if (!m_data->handle) {
      delete m_data;
      throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again), "Failed to create thread");
    }
  }


  thread::~thread() {
    if (joinable())
      std::terminate();
  }


  void thread::join() {
    if (!joinable())
      throw std::system_error(std::make_error_code(std::errc::invalid_argument), "Thread not joinable");

    if (get_id() == this_thread::get_id())
      throw std::system_error(std::make_error_code(std::errc::resource_deadlock_would_occur), "Cannot join current thread");

    if(::WaitForSingleObjectEx(m_data->handle, INFINITE, FALSE) == WAIT_FAILED)
      throw std::system_error(std::make_error_code(std::errc::invalid_argument), "Joining thread failed");

    detach();
  }


  void thread::set_priority(ThreadPriority priority) {
    int32_t value;
    ULONG controlMask = 0;
    ULONG stateMask = 0;
    switch (priority) {
      default:
      case ThreadPriority::Normal:
        value = THREAD_PRIORITY_NORMAL;
        break;
      case ThreadPriority::Lowest:
        value = THREAD_PRIORITY_LOWEST;
        controlMask = DxvkThreadPowerThrottlingExecSpeed;
        stateMask = DxvkThreadPowerThrottlingExecSpeed;
        break;
    }

    if (m_data) {
      ::SetThreadPriority(m_data->handle, int32_t(value));
      setThreadPowerThrottling(m_data->handle, controlMask, stateMask);
    }
  }


  uint32_t thread::hardware_concurrency() {
    SYSTEM_INFO info = { };
    ::GetSystemInfo(&info);
    return info.dwNumberOfProcessors;
  }


  DWORD WINAPI thread::threadProc(void* arg) {
    auto data = reinterpret_cast<ThreadData*>(arg);
    DWORD exitCode = 0;

    try {
      data->proc();
    } catch (...) {
      exitCode = 1;
    }

    data->decRef();
    return exitCode;
  }

}


namespace dxvk::this_thread {

  void set_latency_critical() {
    setThreadPowerThrottling(::GetCurrentThread(), DxvkThreadPowerThrottlingExecSpeed, 0);
  }


  bool isInModuleDetachment() {
    using PFN_RtlDllShutdownInProgress = BOOLEAN (NTAPI *)();

    static auto RtlDllShutdownInProgress = reinterpret_cast<PFN_RtlDllShutdownInProgress>(
      ::GetProcAddress(::GetModuleHandleW(L"ntdll.dll"), "RtlDllShutdownInProgress"));

    return RtlDllShutdownInProgress();
  }

}

#else

#ifdef __linux__
#include <cerrno>
#include <cstdint>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace dxvk::this_thread {
  
  static std::atomic<uint32_t> g_threadCtr = { 0u };
  static thread_local uint32_t g_threadId  = 0u;
  
  // This implementation returns thread ids unique to the current instance.
  // ie. if you use this across multiple .so's then you might get conflicting ids.
  //
  // This isn't an issue for us, as it is only used by the spinlock implementation,
  // but may be for you if you use this elsewhere.
  uint32_t get_id() {
    if (unlikely(!g_threadId))
      g_threadId = ++g_threadCtr;

    return g_threadId;
  }


  void set_latency_critical() {
#if defined(__linux__) && defined(SYS_sched_setattr)
    struct DxvkSchedAttr {
      uint32_t size;
      uint32_t sched_policy;
      uint64_t sched_flags;
      int32_t  sched_nice;
      uint32_t sched_priority;
      uint64_t sched_runtime;
      uint64_t sched_deadline;
      uint64_t sched_period;
      uint32_t sched_util_min;
      uint32_t sched_util_max;
    };
    static_assert(sizeof(DxvkSchedAttr) == 56);

    constexpr uint64_t SchedFlagKeepPolicy   = 0x08u;
    constexpr uint64_t SchedFlagKeepParams   = 0x10u;
    constexpr uint64_t SchedFlagUtilClampMin = 0x20u;
    constexpr uint32_t SchedCapacityScale    = 1024u;

    DxvkSchedAttr attr = { };
    attr.size           = sizeof(attr);
    attr.sched_flags    = SchedFlagKeepPolicy | SchedFlagKeepParams | SchedFlagUtilClampMin;
    attr.sched_util_min = SchedCapacityScale;

    const int savedErrno = errno;
    ::syscall(SYS_sched_setattr, 0, &attr, 0);
    errno = savedErrno;
#endif
  }

}

#endif
