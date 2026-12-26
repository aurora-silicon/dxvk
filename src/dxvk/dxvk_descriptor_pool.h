#pragma once

#include <array>
#include <cstring>
#include <type_traits>
#include <vector>

#include "dxvk_descriptor.h"
#include "dxvk_pipelayout.h"
#include "dxvk_recycler.h"
#include "dxvk_stats.h"

namespace dxvk {

  class DxvkDevice;

  /**
   * \brief Cache key element for a single legacy descriptor
   *
   * Combines the monotonic virtual resource cookie and storage version with
   * the exact Vulkan descriptor fields so handle reuse or resource relocation
   * can never alias a previously cached descriptor set.
   */
  struct DxvkDescriptorCacheItem {
    uint64_t resourceCookie  = 0u;
    uint32_t resourceVersion = 0u;
    uint32_t descriptorType  = 0u;
    uint64_t word0           = 0u;
    uint64_t word1           = 0u;
    uint64_t word2           = 0u;

    template<typename T>
    static uint64_t encodeHandle(T handle) {
      if constexpr (std::is_pointer_v<T>)
        return uint64_t(reinterpret_cast<uintptr_t>(handle));
      else
        return uint64_t(handle);
    }

    static DxvkDescriptorCacheItem makeBuffer(
            uint64_t                      cookie,
            uint32_t                      version,
            VkDescriptorType              type,
      const VkDescriptorBufferInfo&       info) {
      DxvkDescriptorCacheItem item;
      item.resourceCookie  = cookie;
      item.resourceVersion = version;
      item.descriptorType  = uint32_t(type);
      item.word0           = encodeHandle(info.buffer);
      item.word1           = info.offset;
      item.word2           = info.range;
      return item;
    }

    static DxvkDescriptorCacheItem makeImage(
            uint64_t                      cookie,
            uint32_t                      version,
            VkDescriptorType              type,
      const VkDescriptorImageInfo&        info) {
      DxvkDescriptorCacheItem item;
      item.resourceCookie  = cookie;
      item.resourceVersion = version;
      item.descriptorType  = uint32_t(type);
      item.word0           = encodeHandle(info.imageView);
      item.word1           = uint64_t(info.imageLayout);
      item.word2           = encodeHandle(info.sampler);
      return item;
    }

    static DxvkDescriptorCacheItem makeTexelBuffer(
            uint64_t                      cookie,
            uint32_t                      version,
            VkDescriptorType              type,
            VkBufferView                  view) {
      DxvkDescriptorCacheItem item;
      item.resourceCookie  = cookie;
      item.resourceVersion = version;
      item.descriptorType  = uint32_t(type);
      item.word0           = encodeHandle(view);
      item.word1           = 0u;
      item.word2           = 0u;
      return item;
    }
  };

  static_assert(sizeof(DxvkDescriptorCacheItem) == 40u);


  /**
   * \brief Single-threaded per-pool-epoch descriptor set cache
   *
   * Caches immutable legacy descriptor sets allocated from the currently
   * active descriptor pool. Invalidated in O(1) whenever the pool rotates.
   */
  class DxvkDescriptorSetCache {
  public:

    static constexpr uint32_t MaxCachedDescriptors = 32u;
    static constexpr uint32_t MaxEntries           = 4096u;
    static constexpr uint32_t SlotCount            = 8192u;
    static constexpr uint32_t SlotMask             = SlotCount - 1u;
    static constexpr uint32_t MaxProbeLength       = 8u;

    DxvkDescriptorSetCache() = default;

    /**
     * \brief Computes 64-bit hash for a descriptor set key
     *
     * \param [in] layout Vulkan descriptor set layout
     * \param [in] itemCount Number of descriptor items
     * \param [in] items Descriptor key items
     * \returns 64-bit key hash
     */
    static uint64_t computeHash(
            VkDescriptorSetLayout         layout,
            uint32_t                      itemCount,
      const DxvkDescriptorCacheItem*      items) {
      uint64_t h = mix64(DxvkDescriptorCacheItem::encodeHandle(layout) ^ (uint64_t(itemCount) << 48u));

      for (uint32_t i = 0u; i < itemCount; i++) {
        const auto& item = items[i];
        h = mix64(h ^ item.resourceCookie);
        h = mix64(h ^ (uint64_t(item.resourceVersion) | (uint64_t(item.descriptorType) << 32u)));
        h = mix64(h ^ item.word0);
        h = mix64(h ^ item.word1);
        h = mix64(h ^ item.word2);
      }

      return h;
    }

    /**
     * \brief Looks up a cached descriptor set in the current epoch
     *
     * \param [in] keyHash Pre-computed hash from \c computeHash
     * \param [in] layout Descriptor set layout
     * \param [in] itemCount Number of descriptor items
     * \param [in] items Descriptor key items
     * \returns Cached descriptor set, or \c VK_NULL_HANDLE on miss
     */
    VkDescriptorSet find(
            uint64_t                      keyHash,
            VkDescriptorSetLayout         layout,
            uint32_t                      itemCount,
      const DxvkDescriptorCacheItem*      items) const {
      if (!itemCount || itemCount > MaxCachedDescriptors || m_entries.empty())
        return VK_NULL_HANDLE;

      uint32_t base = uint32_t(keyHash) & SlotMask;

      for (uint32_t probe = 0u; probe < MaxProbeLength; probe++) {
        const auto& slot = m_slots[(base + probe) & SlotMask];

        if (slot.epoch != m_epoch)
          return VK_NULL_HANDLE;

        if (slot.hash == keyHash) {
          const auto& entry = m_entries[slot.entryIndex];

          if (entry.layout == layout
           && entry.itemCount == itemCount
           && std::memcmp(&m_items[entry.itemOffset], items,
                itemCount * sizeof(DxvkDescriptorCacheItem)) == 0)
            return entry.set;
        }
      }

      return VK_NULL_HANDLE;
    }

    /**
     * \brief Inserts a newly allocated descriptor set into the current epoch
     *
     * \param [in] keyHash Pre-computed hash from \c computeHash
     * \param [in] layout Descriptor set layout
     * \param [in] itemCount Number of descriptor items
     * \param [in] items Descriptor key items
     * \param [in] set Descriptor set handle from the active pool
     */
    void insert(
            uint64_t                      keyHash,
            VkDescriptorSetLayout         layout,
            uint32_t                      itemCount,
      const DxvkDescriptorCacheItem*      items,
            VkDescriptorSet               set) {
      if (!itemCount || itemCount > MaxCachedDescriptors || !set || m_entries.size() >= MaxEntries)
        return;

      uint32_t base = uint32_t(keyHash) & SlotMask;
      uint32_t targetSlot = ~0u;

      for (uint32_t probe = 0u; probe < MaxProbeLength; probe++) {
        uint32_t slotIdx = (base + probe) & SlotMask;
        const auto& slot = m_slots[slotIdx];

        if (slot.epoch != m_epoch) {
          targetSlot = slotIdx;
          break;
        }

        if (slot.hash == keyHash) {
          auto& entry = m_entries[slot.entryIndex];

          if (entry.layout == layout
           && entry.itemCount == itemCount
           && std::memcmp(&m_items[entry.itemOffset], items,
                itemCount * sizeof(DxvkDescriptorCacheItem)) == 0) {
            entry.set = set;
            return;
          }
        }
      }

      if (targetSlot == ~0u)
        return;

      uint32_t entryIndex = uint32_t(m_entries.size());
      uint32_t itemOffset = uint32_t(m_items.size());

      m_items.insert(m_items.end(), items, items + itemCount);

      auto& entry = m_entries.emplace_back();
      entry.layout = layout;
      entry.set = set;
      entry.itemOffset = itemOffset;
      entry.itemCount = itemCount;

      auto& slot = m_slots[targetSlot];
      slot.hash = keyHash;
      slot.epoch = m_epoch;
      slot.entryIndex = entryIndex;
    }

    /**
     * \brief Invalidates all cached entries in O(1)
     */
    void reset() {
      m_entries.clear();
      m_items.clear();

      if (unlikely(++m_epoch == 0u)) {
        for (auto& slot : m_slots)
          slot.epoch = 0u;
        m_epoch = 1u;
      }
    }

    /**
     * \brief Queries number of cached entries in the current epoch
     * \returns Cached entry count
     */
    uint32_t size() const {
      return uint32_t(m_entries.size());
    }

  private:

    struct Slot {
      uint64_t hash       = 0u;
      uint32_t epoch      = 0u;
      uint32_t entryIndex = 0u;
    };

    struct Entry {
      VkDescriptorSetLayout layout     = VK_NULL_HANDLE;
      VkDescriptorSet       set        = VK_NULL_HANDLE;
      uint32_t              itemOffset = 0u;
      uint32_t              itemCount  = 0u;
    };

    uint32_t m_epoch = 1u;

    std::array<Slot, SlotCount>          m_slots   = { };
    std::vector<Entry>                   m_entries;
    std::vector<DxvkDescriptorCacheItem> m_items;

    static uint64_t mix64(uint64_t x) {
      x += 0x9e3779b97f4a7c15ull;
      x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ull;
      x = (x ^ (x >> 27u)) * 0x94d049bb133111ebull;
      return x ^ (x >> 31u);
    }

  };
  
  /**
   * \brief Descriptor pool
   *
   * Legacy descriptor pool allocator with submission-based lifetime
   * tracking.
   */
  class DxvkDescriptorPool : public RcObject {
    constexpr static uint32_t MaxDesiredPoolCount = 2;
  public:

    DxvkDescriptorPool(DxvkDevice* device);

    ~DxvkDescriptorPool();

    /**
     * \brief Looks up a cached descriptor set in the active pool epoch
     *
     * On a hit, updates the active pool's submission tracking ID so the
     * pool remains alive until \c trackingId completes on the GPU.
     * \param [in] trackingId Submission tracking ID
     * \param [in] keyHash Pre-computed key hash
     * \param [in] layout Descriptor set layout
     * \param [in] itemCount Number of descriptor items
     * \param [in] items Descriptor key items
     * \returns Cached descriptor set, or \c VK_NULL_HANDLE on miss
     */
    VkDescriptorSet findCached(
            uint64_t                      trackingId,
            uint64_t                      keyHash,
            VkDescriptorSetLayout         layout,
            uint32_t                      itemCount,
      const DxvkDescriptorCacheItem*      items);

    /**
     * \brief Caches a freshly populated descriptor set in the active pool epoch
     *
     * \param [in] keyHash Pre-computed key hash
     * \param [in] layout Descriptor set layout
     * \param [in] itemCount Number of descriptor items
     * \param [in] items Descriptor key items
     * \param [in] set Descriptor set allocated from the active pool
     */
    void insertCached(
            uint64_t                      keyHash,
            VkDescriptorSetLayout         layout,
            uint32_t                      itemCount,
      const DxvkDescriptorCacheItem*      items,
            VkDescriptorSet               set);

    /**
     * \brief Allocates one or multiple descriptor sets
     *
     * \param [in] trackingId Submission tracking ID
     * \param [in] layout Pipeline layout
     * \param [in] setMask Descriptor set mask
     * \param [out] sets Descriptor sets
     */
    void alloc(
            uint64_t                  trackingId,
      const DxvkPipelineLayout*       layout,
            uint32_t                  setMask,
            VkDescriptorSet*          sets);

    /**
     * \brief Allocates a single descriptor set
     *
     * \param [in] trackingId Submission tracking ID
     * \param [in] layout Descriptor set layout
     * \returns The descriptor set
     */
    VkDescriptorSet alloc(
            uint64_t                  trackingId,
      const DxvkDescriptorSetLayout*  layout);

    /**
     * \brief Allocates a single descriptor set
     *
     * \param [in] trackingId Submission tracking ID
     * \param [in] layout Descriptor set layout
     * \returns The descriptor set
     */
    VkDescriptorSet alloc(
            uint64_t                  trackingId,
            VkDescriptorSetLayout     layout);

    /**
     * \brief Declares given submission ID as complete
     *
     * Used for tracking descriptor pool lifetimes.
     * \param [in] trackingId last completed tracking ID
     */
    void notifyCompletion(
            uint64_t                    trackingId);

    /**
     * \brief Updates stat counters with set count
     * \param [out] counters Stat counters
     */
    void updateStats(DxvkStatCounters& counters);

  private:

    DxvkDevice* m_device = nullptr;

    uint64_t m_setsAllocated = 0u;

    enum class Status : uint32_t {
      Reset     = 0,
      InUse     = 1,
      InFlight  = 2,
    };

    struct DescriptorPool {
      VkDescriptorPool pool = VK_NULL_HANDLE;
      uint64_t trackingId = 0u;
      Status status = Status::Reset;
    };

    dxvk::mutex m_mutex;

    small_vector<DescriptorPool, 64u> m_pools;
    std::pair<size_t, DescriptorPool> m_pool;

    DxvkDescriptorSetCache m_setCache;

    void allocSets(
            uint64_t                  trackingId,
            uint32_t                  setCount,
      const VkDescriptorSetLayout*    layouts,
            VkDescriptorSet*          sets);

    std::pair<size_t, DescriptorPool> getNextPool();

    VkDescriptorPool createDescriptorPool() const;

  };
  
}
