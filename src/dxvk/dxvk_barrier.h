#pragma once

#include <utility>
#include <vector>

#include "dxvk_buffer.h"
#include "dxvk_cmdlist.h"
#include "dxvk_image.h"

namespace dxvk {

  /**
   * \brief Buffer access info
   */
  struct DxvkResourceAccess {
    DxvkResourceAccess() = default;

    DxvkResourceAccess(
            DxvkBuffer&               resource,
            VkDeviceSize              offset,
            VkDeviceSize              size,
            VkPipelineStageFlags2     dstStages,
            VkAccessFlags2            dstAccess)
    : stages      (dstStages),
      access      (dstAccess),
      buffer      (&resource),
      bufferOffset(offset),
      bufferSize  (size) { }

    DxvkResourceAccess(
            DxvkBufferView&           view,
            VkPipelineStageFlags2     dstStages,
            VkAccessFlags2            dstAccess)
    : stages      (dstStages),
      access      (dstAccess),
      buffer      (view.buffer()),
      bufferOffset(view.info().offset),
      bufferSize  (view.info().size) { }

    DxvkResourceAccess(
            DxvkBufferView&           view,
            VkDeviceSize              offset,
            VkDeviceSize              size,
            VkPipelineStageFlags2     dstStages,
            VkAccessFlags2            dstAccess)
    : stages      (dstStages),
      access      (dstAccess),
      buffer      (view.buffer()) {
      auto* formatInfo = view.formatInfo();

      VkDeviceSize elementSize = formatInfo
        ? formatInfo->elementSize
        : 1u;

      bufferOffset = elementSize * offset + view.info().offset;
      bufferSize = elementSize * size;
    }

    DxvkResourceAccess(
            DxvkImage&                resource,
      const VkImageSubresourceRange&  subresources,
            VkImageLayout             dstLayout,
            VkPipelineStageFlags2     dstStages,
            VkAccessFlags2            dstAccess,
            bool                      discardImage)
    : stages      (dstStages),
      access      (dstAccess),
      image       (&resource),
      imageSubresources(subresources),
      imageLayout (dstLayout),
      discard     (discardImage) { }

    DxvkResourceAccess(
            DxvkImageView&            view,
            VkPipelineStageFlags2     dstStages,
            VkAccessFlags2            dstAccess,
            bool                      discardView)
    : stages      (dstStages),
      access      (dstAccess),
      image       (view.image()),
      imageSubresources(view.imageSubresources()),
      imageLayout (view.getLayout()),
      discard     (discardView) { }

    VkPipelineStageFlags2 stages = 0u;
    VkAccessFlags2 access = 0u;

    DxvkBuffer* buffer = nullptr;
    VkDeviceSize bufferOffset = 0u;
    VkDeviceSize bufferSize = 0u;

    DxvkImage* image = nullptr;
    VkImageSubresourceRange imageSubresources = { };
    VkOffset3D imageOffset = { };
    VkExtent3D imageExtent = { };
    VkImageLayout imageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkBool32 discard = VK_FALSE;
  };


  /**
   * \brief Address range
   */
  struct DxvkAddressRange {
    /// Unique resource handle
    bit::uint48_t resource = bit::uint48_t(0u);
    /// Access modes used for the given address range
    DxvkAccessOp accessOp = DxvkAccessOp::None;
    /// Range start. For buffers, this shall be a byte offset,
    /// images can encode the first subresource index here.
    uint64_t rangeStart = 0u;
    /// Range end. For buffers, this is the offset of the last byte
    /// included in the range, i.e. offset + size - 1. For images,
    /// this is the last subresource included in the range.
    uint64_t rangeEnd = 0u;

    bool contains(const DxvkAddressRange& other) const {
      return uint64_t(resource) == uint64_t(other.resource)
          && rangeStart <= other.rangeStart
          && rangeEnd >= other.rangeEnd;
    }

    bool overlaps(const DxvkAddressRange& other) const {
      return uint64_t(resource) == uint64_t(other.resource)
          && rangeEnd >= other.rangeStart
          && rangeStart <= other.rangeEnd;
    }

    bool lt(const DxvkAddressRange& other) const {
      return (uint64_t(resource) < uint64_t(other.resource))
          || (uint64_t(resource) == uint64_t(other.resource) && rangeStart < other.rangeStart);
    }
  };


  /**
   * \brief Barrier tree node
   *
   * Node of a red-black tree, consisting of a packed node
   * header as well as aresource address range. GCC generates
   * weird code with bitfields here, so pack manually.
   */
  struct DxvkBarrierTreeNode {
    constexpr static uint64_t NodeIndexMask = (1u << 21) - 1u;

    // Packed header with node indices and the node color.
    // [0:0]: Set if the node is red, clear otherwise.
    // [21:1]: Index of the left child node, may be 0.
    // [42:22]: Index of the right child node, may be 0.
    // [43:63]: Index of the parent node, may be 0 for the root.
    uint64_t header = 0u;

    // Address range of the node
    DxvkAddressRange addressRange = { };

    void setRed(bool red) {
      header &= ~uint64_t(1u);
      header |= uint64_t(red);
    }

    bool isRed() const {
      return header & 1u;
    }

    void setParent(uint32_t node) {
      header &= ~(NodeIndexMask << 43);
      header |= uint64_t(node) << 43;
    }

    void setChild(uint32_t index, uint32_t node) {
      uint32_t shift = (index ? 22 : 1);
      header &= ~(NodeIndexMask << shift);
      header |= uint64_t(node) << shift;
    }

    uint32_t parent() const {
      return uint32_t((header >> 43) & NodeIndexMask);
    }

    uint32_t child(uint32_t index) const {
      uint32_t shift = (index ? 22 : 1);
      return uint32_t((header >> shift) & NodeIndexMask);
    }

    bool isRoot() const {
      return parent() == 0u;
    }
  };


  /**
   * \brief Barrier tracker
   *
   * Provides a two-part hash table for read and written resource
   * ranges, which is backed by binary trees to handle individual
   * address ranges as well as collisions.
   */
  class DxvkBarrierTracker {
    constexpr static uint32_t HashTableSize = 32u;
  public:

    DxvkBarrierTracker();

    ~DxvkBarrierTracker();

    /**
     * \brief Checks whether there is a pending access of a given type
     *
     * \param [in] range Resource range
     * \param [in] accessType Access type
     * \returns \c true if the range has a pending access
     */
    bool findRange(
      const DxvkAddressRange&           range,
            DxvkAccess                  accessType) const;

    /**
     * \brief Inserts address range for a given access type
     *
     * \param [in] range Resource range
     * \param [in] accessType Access type
     */
    void insertRange(
      const DxvkAddressRange&           range,
            DxvkAccess                  accessType);

    /**
     * \brief Clears the entire structure
     *
     * Invalidates all hash table entries and trees.
     */
    void clear();

    /**
     * \brief Checks whether any resources are dirty
     * \returns \c true if the tracker is empty.
     */
    bool empty() const {
      return !m_rootMaskValid;
    }

  private:

    uint64_t m_rootMaskValid = 0u;
    uint64_t m_rootMaskSubtree = 0u;

    std::vector<DxvkBarrierTreeNode>  m_nodes;
    std::vector<uint32_t>             m_free;

    uint32_t allocateNode();

    void freeNode(uint32_t node);

    uint32_t findNode(
      const DxvkAddressRange&           range,
            uint32_t                    rootIndex) const;

    uint32_t insertNode(
      const DxvkAddressRange&           range,
            uint32_t                    rootIndex);

    void removeNode(
            uint32_t                    nodeIndex,
            uint32_t                    rootIndex);

    void rebalancePostInsert(
            uint32_t                    nodeIndex,
            uint32_t                    rootIndex);

    void rotateLeft(
            uint32_t                    nodeIndex,
            uint32_t                    rootIndex);

    void rotateRight(
            uint32_t                    nodeIndex,
            uint32_t                    rootIndex);

    static uint32_t computeRootIndex(
      const DxvkAddressRange&           range,
            DxvkAccess                  access) {
      // TODO revisit once we use internal allocation
      // objects or resource cookies here.
      size_t hash = uint64_t(range.resource) * 93887;
             hash ^= (hash >> 16);

      // Reserve the upper half of the implicit hash table for written
      // ranges, and add 1 because 0 refers to the actual null node.
      return 1u + (hash % HashTableSize) + (access == DxvkAccess::Write ? HashTableSize : 0u);
    }

  };


  /**
   * \brief Per-image destination stage filter
   *
   * Associates a Vulkan image handle with the exact destination
   * pipeline stages accessed by the upcoming draw or dispatch.
   */
  struct DxvkImageStageFilter {
    VkImage               image     = VK_NULL_HANDLE;
    VkPipelineStageFlags2 dstStages = 0u;
  };


  /**
   * \brief Barrier batch
   *
   * Simple helper class to accumulate barriers that can then
   * be recorded into a command buffer in a single step.
   */
  class DxvkBarrierBatch {

  public:

    DxvkBarrierBatch(const DxvkDevice& device, DxvkCmdBuffer cmdBuffer);
    ~DxvkBarrierBatch();

    /**
     * \brief Adds a memory barrier
     *
     * Host read access will only be flushed
     * at the end of a command list.
     * \param [in] barrier Memory barrier
     */
    void addMemoryBarrier(
      const VkMemoryBarrier2&           barrier);

    /**
     * \brief Adds an image barrier
     *
     * This will automatically turn into a normal memory barrier
     * if no queue family ownership transfer or layout transition
     * happens.
     * \param [in] barrier Memory barrier
     */
    void addImageBarrier(
      const VkImageMemoryBarrier2&      barrier);

    /**
     * \brief Flushes batched memory barriers
     * \param [in] list Command list
     */
    void flush(
      const Rc<DxvkCommandList>&        list);

    /**
     * \brief Flushes only the requested destination stage slices
     *
     * Emits memory barriers narrowed to \c memDstStageFilter and image
     * barriers narrowed to \c imgDstStageFilter while retaining any
     * remaining destination stages in a deferred batch that is flushed
     * when a subsequent consumer requires them or on the next full flush.
     * \param [in] list Command list
     * \param [in] memDstStageFilter Destination stages for memory barriers
     * \param [in] imgDstStageFilter Destination stages for image barriers
     */
    void flushStages(
      const Rc<DxvkCommandList>&        list,
            VkPipelineStageFlags2       memDstStageFilter,
            VkPipelineStageFlags2       imgDstStageFilter);

    /**
     * \brief Flushes memory stages and per-image destination stage slices
     *
     * Emits memory barriers narrowed to \c memDstStageFilter and extracts
     * per-image destination stage slices only for images present in
     * \c imageFilters. All remaining image barriers and stages are moved
     * into the deferred batch; passing \c imageFilterCount == 0 defers
     * every pending image barrier without emitting any image slice.
     * \param [in] list Command list
     * \param [in] memDstStageFilter Destination stages for memory barriers
     * \param [in] imageFilters Per-image destination stage filters
     * \param [in] imageFilterCount Number of entries in \c imageFilters
     */
    void flushStages(
      const Rc<DxvkCommandList>&        list,
            VkPipelineStageFlags2       memDstStageFilter,
      const DxvkImageStageFilter*       imageFilters,
            size_t                      imageFilterCount);

    /**
     * \brief Flushes tracked destination stage slices without clearing unrelated barriers
     *
     * Extracts and emits matching destination stage slices in place from
     * both pending and deferred barriers, optionally filtered to a set of
     * target image handles, while leaving unrelated pending barriers intact
     * so resource-tracker state stays valid.
     * \param [in] list Command list
     * \param [in] memDstStageFilter Destination stages for memory barriers
     * \param [in] imgDstStageFilter Destination stages for image barriers
     * \param [in] images Optional list of image handles to match (null matches all)
     * \param [in] imageCount Number of handles in \c images
     * \returns \c true if the slices were emitted cleanly, \c false if an
     *    unsplittable barrier requires a full flush fallback
     */
    bool flushTrackedStages(
      const Rc<DxvkCommandList>&        list,
            VkPipelineStageFlags2       memDstStageFilter,
            VkPipelineStageFlags2       imgDstStageFilter,
      const VkImage*                    images,
            size_t                      imageCount);

    /**
     * \brief Checks whether deferred stage slices can be flushed without a full flush
     *
     * Tests only deferred barriers (ignoring non-deferred pending barriers),
     * matching \c flushDeferredStages.
     * \param [in] memDstStageFilter Destination stages for deferred memory barriers
     * \param [in] imgDstStageFilter Destination stages for deferred image barriers
     * \param [in] images Optional list of image handles to match (null matches all)
     * \param [in] imageCount Number of handles in \c images
     * \returns \c true if \c flushDeferredStages will succeed cleanly
     */
    bool canFlushDeferredStages(
            VkPipelineStageFlags2       memDstStageFilter,
            VkPipelineStageFlags2       imgDstStageFilter,
      const VkImage*                    images,
            size_t                      imageCount) const {
      return !hasUnsplittableDeferredBarriers(
        memDstStageFilter, imgDstStageFilter, images, imageCount);
    }

    /**
     * \brief Flushes only deferred destination stage slices in place
     *
     * Extracts and emits matching destination stage slices strictly from
     * deferred barriers while leaving non-deferred pending barriers intact.
     * Safe to call before beginning a deferred secondary-command-buffer render
     * pass without disturbing barriers recorded for commands inside the pass.
     * \param [in] list Command list
     * \param [in] memDstStageFilter Destination stages for deferred memory barriers
     * \param [in] imgDstStageFilter Destination stages for deferred image barriers
     * \param [in] images Optional list of image handles to match (null matches all)
     * \param [in] imageCount Number of handles in \c images
     * \returns \c true if the slices were emitted cleanly, \c false if an
     *    unsplittable deferred barrier prevents slicing
     */
    bool flushDeferredStages(
      const Rc<DxvkCommandList>&        list,
            VkPipelineStageFlags2       memDstStageFilter,
            VkPipelineStageFlags2       imgDstStageFilter,
      const VkImage*                    images,
            size_t                      imageCount);

    /**
     * \brief Flushes only the compute-relevant destination slice
     * \param [in] list Command list
     * \param [in] dstStageFilter Destination stages to synchronize now
     */
    void flushCompute(
      const Rc<DxvkCommandList>&        list,
            VkPipelineStageFlags2       dstStageFilter) {
      flushStages(list, dstStageFilter, dstStageFilter);
    }

    /**
     * \brief Flushes batched memory and host barriers
     * \param [in] list Command list
     */
    void finalize(
      const Rc<DxvkCommandList>&        list);

    /**
     * \brief Checks whether any deferred stage-sliced barriers are pending
     * \returns \c true if any deferred barriers have not been flushed
     */
    bool hasDeferredBarriers() const {
      return (m_deferredMemoryBarrier.srcStageMask | m_deferredMemoryBarrier.dstStageMask) != 0u
          || !m_deferredImageBarriers.empty();
    }

    /**
     * \brief Checks whether any pending or deferred image barriers exist
     * \returns \c true if any image barriers are queued
     */
    bool hasImageBarriers() const {
      return !m_imageBarriers.empty() || !m_deferredImageBarriers.empty();
    }

    /**
     * \brief Checks whether deferred memory barriers target any of the given stages
     * \param [in] stages Pipeline stages to check
     * \returns \c true if deferred memory barriers target \c stages
     */
    bool hasDeferredMemoryStages(VkPipelineStageFlags2 stages) const {
      return (m_deferredMemoryBarrier.dstStageMask & queryStageMatchMask(stages)) != 0u;
    }

    /**
     * \brief Checks whether deferred image barriers target any of the given stages
     * \param [in] stages Pipeline stages to check
     * \returns \c true if any deferred image barrier targets \c stages
     */
    bool hasDeferredImageStages(VkPipelineStageFlags2 stages) const {
      VkPipelineStageFlags2 matchMask = queryStageMatchMask(stages);

      for (const auto& b : m_deferredImageBarriers) {
        if (b.dstStageMask & matchMask)
          return true;
      }

      return false;
    }

    static bool imageSubresourceRangesOverlap(
      const VkImageSubresourceRange&  a,
      const VkImageSubresourceRange&  b) {
      if (!(a.aspectMask & b.aspectMask)
       || !a.levelCount || !b.levelCount || !a.layerCount || !b.layerCount)
        return false;

      bool mipOverlap = (a.levelCount == VK_REMAINING_MIP_LEVELS || b.levelCount == VK_REMAINING_MIP_LEVELS)
        ? (a.levelCount == VK_REMAINING_MIP_LEVELS
            ? (b.levelCount == VK_REMAINING_MIP_LEVELS || a.baseMipLevel < b.baseMipLevel + b.levelCount)
            : b.baseMipLevel < a.baseMipLevel + a.levelCount)
        : (a.baseMipLevel < b.baseMipLevel + b.levelCount && a.baseMipLevel + a.levelCount > b.baseMipLevel);

      if (!mipOverlap)
        return false;

      return (a.layerCount == VK_REMAINING_ARRAY_LAYERS || b.layerCount == VK_REMAINING_ARRAY_LAYERS)
        ? (a.layerCount == VK_REMAINING_ARRAY_LAYERS
            ? (b.layerCount == VK_REMAINING_ARRAY_LAYERS || a.baseArrayLayer < b.baseArrayLayer + b.layerCount)
            : b.baseArrayLayer < a.baseArrayLayer + a.layerCount)
        : (a.baseArrayLayer < b.baseArrayLayer + b.layerCount && a.baseArrayLayer + a.layerCount > b.baseArrayLayer);
    }

    /**
     * \brief Checks whether a specific image has a deferred barrier for the given stages
     * \param [in] image Vulkan image handle
     * \param [in] stages Pipeline stages to check
     * \returns \c true if a deferred barrier for \c image targets \c stages
     */
    bool hasDeferredImageBarrier(
            VkImage                     image,
            VkPipelineStageFlags2       stages) const {
      VkPipelineStageFlags2 matchMask = queryStageMatchMask(stages);

      for (const auto& b : m_deferredImageBarriers) {
        if (b.image == image && (b.dstStageMask & matchMask))
          return true;
      }

      return false;
    }

    bool hasDeferredImageBarrier(
            VkImage                     image,
      const VkImageSubresourceRange&    subresources,
            VkPipelineStageFlags2       stages) const {
      VkPipelineStageFlags2 matchMask = queryStageMatchMask(stages);

      for (const auto& b : m_deferredImageBarriers) {
        if (b.image == image && (b.dstStageMask & matchMask)
         && imageSubresourceRangesOverlap(b.subresourceRange, subresources))
          return true;
      }

      return false;
    }

    bool hasPendingBarrierForImage(
            VkImage                     image,
      const VkImageSubresourceRange&    subresources,
            VkPipelineStageFlags2       stages) const {
      VkPipelineStageFlags2 matchMask = queryStageMatchMask(stages);

      if ((m_memoryBarrier.dstStageMask & matchMask)
       || (m_deferredMemoryBarrier.dstStageMask & matchMask))
        return true;

      for (const auto& b : m_imageBarriers) {
        if (b.image == image
         && (b.oldLayout != b.newLayout || (b.dstStageMask & matchMask))
         && imageSubresourceRangesOverlap(b.subresourceRange, subresources))
          return true;
      }

      for (const auto& b : m_deferredImageBarriers) {
        if (b.image == image
         && (b.oldLayout != b.newLayout || (b.dstStageMask & matchMask))
         && imageSubresourceRangesOverlap(b.subresourceRange, subresources))
          return true;
      }

      return false;
    }

    /**
     * \brief Checks whether deferred barriers target any of the given stages
     * \param [in] stages Pipeline stages to check
     * \returns \c true if any deferred barrier targets \c stages
     */
    bool hasDeferredStages(VkPipelineStageFlags2 stages) const {
      return hasDeferredMemoryStages(stages) || hasDeferredImageStages(stages);
    }

    /**
     * \brief Check whether there are pending layout transitions
     * \returns \c true if there are any image layout transitions
     */
    bool hasLayoutTransitions() const {
      return !m_imageBarriers.empty();
    }

    /**
     * \brief Checks whether there are non-deferred barriers using the given source stages
     * \returns \c true if any non-deferred barriers use the given source stages
     */
    bool hasPendingStages(VkPipelineStageFlags2 stages) const {
      if (m_memoryBarrier.srcStageMask & stages)
        return true;

      for (const auto& b : m_imageBarriers) {
        if (b.srcStageMask & stages)
          return true;
      }

      return false;
    }

    /**
     * \brief Checks whether there are non-deferred barriers using any of the given access flags
     * \returns \c true if any non-deferred barriers use the given source access flags
     */
    bool hasPendingAccess(VkAccessFlags2 access) const {
      access |= VK_ACCESS_2_MEMORY_WRITE_BIT;

      if (m_memoryBarrier.srcAccessMask & access)
        return true;

      for (const auto& b : m_imageBarriers) {
        if (b.srcAccessMask & access)
          return true;
      }

      return false;
    }

    /**
     * \brief Checks whether any non-deferred pending write targets the given stages
     *
     * Deferred barriers are checked directly on every draw and dispatch
     * regardless of pass synchronization mode, so only non-deferred pending
     * writes prevent reverting a large unsynchronized pass to synchronized mode.
     * \param [in] memStages Memory barrier destination stages
     * \param [in] imgStages Image barrier destination stages
     * \returns \c true if a non-deferred write barrier targets any of those stages
     */
    bool hasPendingWriteForStages(
            VkPipelineStageFlags2       memStages,
            VkPipelineStageFlags2       imgStages) const {
      constexpr VkAccessFlags2 WriteMask = vk::AccessWriteMask2 | VK_ACCESS_2_MEMORY_WRITE_BIT;
      VkPipelineStageFlags2 memMatch = expandStageMatchMask(memStages);
      VkPipelineStageFlags2 imgMatch = expandStageMatchMask(imgStages);

      if ((m_memoryBarrier.srcAccessMask & WriteMask) && (m_memoryBarrier.dstStageMask & memMatch))
        return true;

      for (const auto& b : m_imageBarriers) {
        if ((b.srcAccessMask & WriteMask) && (b.dstStageMask & imgMatch))
          return true;
      }

      return false;
    }

    /**
     * \brief Checks whether there are non-deferred barriers targeting any of the given access flags
     *
     * \param [in] access Access flags to check. Will implicitly also include
     *             checks for memory read/write as necessary.
     * \returns \c true if any non-deferred barriers target the given access flags
     */
    bool hasTargetAccess(VkAccessFlags2 access) const {
      if (access & vk::AccessReadMask2) access |= VK_ACCESS_2_MEMORY_READ_BIT;
      if (access & vk::AccessWriteMask2) access |= VK_ACCESS_2_MEMORY_WRITE_BIT;

      if (m_memoryBarrier.dstAccessMask & access)
        return true;

      for (const auto& b : m_imageBarriers) {
        if (b.dstAccessMask & access)
          return true;
      }

      return false;
    }

  private:

    DxvkCmdBuffer         m_cmdBuffer;

    VkMemoryBarrier2      m_memoryBarrier = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    VkMemoryBarrier2      m_deferredMemoryBarrier = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };

    VkPipelineStageFlags2 m_hostSrcStages = 0u;
    VkAccessFlags2        m_hostDstAccess = 0u;

    bool                  m_keepImageBarriers = false;

    std::vector<VkImageMemoryBarrier2> m_imageBarriers = { };
    std::vector<VkImageMemoryBarrier2> m_deferredImageBarriers = { };

    static constexpr VkPipelineStageFlags2 GraphicsStages
      = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT
      | VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT
      | vk::StagePreRasterWriteMask
      | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
      | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
      | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT
      | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

    static VkPipelineStageFlags2 expandStageMatchMask(
            VkPipelineStageFlags2       stages) {
      if (!stages)
        return 0u;

      VkPipelineStageFlags2 matchMask = stages | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

      if (stages & GraphicsStages)
        matchMask |= VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;

      return matchMask;
    }

    // Like expandStageMatchMask, but also matches the other way around: a query
    // for all stages must find barriers that only list specific ones.
    static VkPipelineStageFlags2 queryStageMatchMask(
            VkPipelineStageFlags2       stages) {
      if (stages & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)
        return ~VkPipelineStageFlags2(0u);

      if (stages & VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT)
        stages |= GraphicsStages;

      return expandStageMatchMask(stages);
    }

    static bool matchesImageFilter(
            VkImage                     image,
      const VkImage*                    images,
            size_t                      imageCount) {
      if (!images)
        return true;

      for (size_t i = 0u; i < imageCount; i++) {
        if (images[i] == image)
          return true;
      }

      return false;
    }

    bool hasUnsplittableBarriers(
            VkPipelineStageFlags2       memDstStageFilter,
            VkPipelineStageFlags2       imgDstStageFilter,
      const VkImage*                    images,
            size_t                      imageCount) const;

    bool hasUnsplittableBarriers(
            VkPipelineStageFlags2       memDstStageFilter,
      const DxvkImageStageFilter*       imageFilters,
            size_t                      imageFilterCount) const;

    bool hasUnsplittableDeferredBarriers(
            VkPipelineStageFlags2       memDstStageFilter,
            VkPipelineStageFlags2       imgDstStageFilter,
      const VkImage*                    images,
            size_t                      imageCount) const;

    void addDeferredImageBarrier(
      const VkImageMemoryBarrier2&      barrier);

    void mergeDeferredBarriers();

  };

}
