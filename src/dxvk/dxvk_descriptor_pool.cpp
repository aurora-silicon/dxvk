#include "dxvk_descriptor_pool.h"
#include "dxvk_device.h"

namespace dxvk {

  DxvkDescriptorPool::DxvkDescriptorPool(
          DxvkDevice*               device)
  : m_device(device), m_pool(0u, DescriptorPool{}) {

  }


  DxvkDescriptorPool::~DxvkDescriptorPool() {
    auto vk = m_device->vkd();

    for (auto pool : m_pools)
      vk->vkDestroyDescriptorPool(vk->device(), pool.pool, nullptr);

    m_device->addStatCtr(DxvkStatCounter::DescriptorPoolCount,
      uint64_t(-int64_t(m_pools.size())));
  }


  VkDescriptorSet DxvkDescriptorPool::findCached(
          uint64_t                      trackingId,
          uint64_t                      keyHash,
          VkDescriptorSetLayout         layout,
          uint32_t                      itemCount,
    const DxvkDescriptorCacheItem*      items) {
    if (unlikely(!m_pool.second.pool))
      return VK_NULL_HANDLE;

    VkDescriptorSet set = m_setCache.find(keyHash, layout, itemCount, items);

    if (set)
      m_pool.second.trackingId = std::max(m_pool.second.trackingId, trackingId);

    return set;
  }


  void DxvkDescriptorPool::insertCached(
          uint64_t                      keyHash,
          VkDescriptorSetLayout         layout,
          uint32_t                      itemCount,
    const DxvkDescriptorCacheItem*      items,
          VkDescriptorSet               set) {
    if (likely(m_pool.second.pool))
      m_setCache.insert(keyHash, layout, itemCount, items, set);
  }


  void DxvkDescriptorPool::alloc(
          uint64_t                  trackingId,
    const DxvkPipelineLayout*       layout,
          uint32_t                  setMask,
          VkDescriptorSet*          sets) {
    if (unlikely(!setMask))
      return;

    std::array<VkDescriptorSetLayout, DxvkDescriptorSets::SetCount> layouts;
    std::array<VkDescriptorSet, DxvkDescriptorSets::SetCount> allocated;
    std::array<uint32_t, DxvkDescriptorSets::SetCount> indices;
    uint32_t setCount = 0u;

    for (auto setIndex : bit::BitMask(setMask)) {
      layouts[setCount] = layout->getDescriptorSetLayout(setIndex)->getSetLayout();
      indices[setCount] = setIndex;
      setCount++;

      if (setCount == layouts.size()) {
        allocSets(trackingId, setCount, layouts.data(), allocated.data());

        for (uint32_t i = 0u; i < setCount; i++)
          sets[indices[i]] = allocated[i];

        setCount = 0u;
      }
    }

    if (setCount) {
      allocSets(trackingId, setCount, layouts.data(), allocated.data());

      for (uint32_t i = 0u; i < setCount; i++)
        sets[indices[i]] = allocated[i];
    }
  }


  VkDescriptorSet DxvkDescriptorPool::alloc(
          uint64_t                  trackingId,
    const DxvkDescriptorSetLayout*  layout) {
    return alloc(trackingId, layout->getSetLayout());
  }


  VkDescriptorSet DxvkDescriptorPool::alloc(
          uint64_t                  trackingId,
          VkDescriptorSetLayout     layout) {
    VkDescriptorSet set = VK_NULL_HANDLE;
    allocSets(trackingId, 1u, &layout, &set);
    return set;
  }


  void DxvkDescriptorPool::allocSets(
          uint64_t                  trackingId,
          uint32_t                  setCount,
    const VkDescriptorSetLayout*    layouts,
          VkDescriptorSet*          sets) {
    auto vk = m_device->vkd();

    VkResult vr = VK_ERROR_OUT_OF_POOL_MEMORY;

    VkDescriptorSetAllocateInfo info = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    info.descriptorPool = m_pool.second.pool;
    info.descriptorSetCount = setCount;
    info.pSetLayouts = layouts;

    if (likely(info.descriptorPool))
      vr = vk->vkAllocateDescriptorSets(vk->device(), &info, sets);

    if (unlikely(vr != VK_SUCCESS)) {
      m_pool = getNextPool();

      info.descriptorPool = m_pool.second.pool;
      vr = vk->vkAllocateDescriptorSets(vk->device(), &info, sets);

      if (vr != VK_SUCCESS)
        throw DxvkError(str::format("Failed to allocate descriptor set: ", vr));
    }

    m_pool.second.trackingId = std::max(m_pool.second.trackingId, trackingId);
    m_setsAllocated += setCount;
  }


  void DxvkDescriptorPool::notifyCompletion(
          uint64_t                    trackingId) {
    small_vector<std::pair<size_t, VkDescriptorPool>, 16u> pools;

    { std::lock_guard lock(m_mutex);

      for (size_t i = 0u; i < m_pools.size(); i++) {
        auto& pool = m_pools[i];

        if (trackingId >= pool.trackingId && pool.status == Status::InFlight)
          pools.push_back(std::make_pair(i, pool.pool));
      }
    }

    if (!pools.empty()) {
      auto vk = m_device->vkd();

      for (const auto& pool : pools)
        vk->vkResetDescriptorPool(vk->device(), pool.second, 0u);

      std::lock_guard lock(m_mutex);

      for (const auto& pool : pools)
        m_pools[pool.first].status = Status::Reset;
    }
  }


  void DxvkDescriptorPool::updateStats(DxvkStatCounters& counters) {
    counters.addCtr(DxvkStatCounter::DescriptorSetCount, m_setsAllocated);
    m_setsAllocated = 0u;
  }


  std::pair<size_t, DxvkDescriptorPool::DescriptorPool> DxvkDescriptorPool::getNextPool() {
    m_setCache.reset();

    std::lock_guard lock(m_mutex);

    // Commit current pool and mark as in flight
    if (m_pool.second.pool) {
      m_pools[m_pool.first] = m_pool.second;
      m_pools[m_pool.first].status = Status::InFlight;
    }

    // Find available pool that's not in use
    for (size_t i = 0u; i < m_pools.size(); i++) {
      if (m_pools[i].status == Status::Reset) {
        m_pools[i].trackingId = 0u;
        m_pools[i].status = Status::InUse;
        return std::make_pair(i, m_pools[i]);
      }
    }

    // Create new pool as necessary
    auto poolIndex = m_pools.size();

    auto& pool = m_pools.emplace_back();
    pool.pool = createDescriptorPool();
    pool.status = Status::InUse;

    return std::make_pair(poolIndex, pool);
  }


  VkDescriptorPool DxvkDescriptorPool::createDescriptorPool() const {
    auto vk = m_device->vkd();

    // Samplers and uniform buffers may be special on some implementations
    // so we should allocate space for a reasonable number of both, but
    // assume that all other descriptor types share pool memory.
    constexpr static uint32_t MaxSets = 4096u;

    static const std::array<VkDescriptorPoolSize, 7u> pools = {{
      { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          MaxSets * 6   },
      { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          MaxSets / 2   },
      { VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,   MaxSets       },
      { VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,   MaxSets / 2   },
      { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         MaxSets * 2   },
      { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         MaxSets       },
      { VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,       MaxSets / 64  },
    }};

    VkDescriptorPoolCreateInfo info = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    info.maxSets       = MaxSets;
    info.poolSizeCount = pools.size();
    info.pPoolSizes    = pools.data();

    VkDescriptorPool pool = VK_NULL_HANDLE;

    VkResult vr = vk->vkCreateDescriptorPool(vk->device(), &info, nullptr, &pool);

    if (vr)
      throw DxvkError(str::format("Failed create descriptor pool: ", vr));

    m_device->addStatCtr(DxvkStatCounter::DescriptorPoolCount, 1);
    return pool;
  }

}
