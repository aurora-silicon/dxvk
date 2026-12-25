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
     * \brief Flushes only the compute-relevant destination slice
     *
     * Emits barriers narrowed to \c dstStageFilter (typically compute
     * plus optional draw-indirect) while retaining any non-compute
     * destination stages in a deferred batch.
     * \param [in] list Command list
     * \param [in] dstStageFilter Destination stages to synchronize now
     */
    void flushCompute(
      const Rc<DxvkCommandList>&        list,
            VkPipelineStageFlags2       dstStageFilter) {
      flushStages(list, dstStageFilter, dstStageFilter);
    }

    /**
     * \brief Flushes barriers narrowed to specific destination stage slices
     *
     * Emits memory barriers narrowed to \c memDstStageFilter and image
     * barriers narrowed to \c imgDstStageFilter, moving any remaining
     * destination stages into the deferred batch for subsequent passes.
     * Intended for callers that clear the barrier tracker afterward.
     * \param [in] list Command list
     * \param [in] memDstStageFilter Memory barrier destination stages
     * \param [in] imgDstStageFilter Image barrier destination stages
     */
    void flushStages(
      const Rc<DxvkCommandList>&        list,
            VkPipelineStageFlags2       memDstStageFilter,
            VkPipelineStageFlags2       imgDstStageFilter);

    /**
     * \brief Flushes a stage slice in place without moving tracked barriers
     *
     * Emits matching destination stage slices from pending and deferred
     * barriers while leaving remaining stages of tracked barriers in the
     * pending batch so the caller can keep its barrier tracker intact.
     * If \c images is non-null, only image barriers matching one of the
     * given image handles are sliced.
     * \param [in] list Command list
     * \param [in] memDstStageFilter Memory barrier destination stages
     * \param [in] imgDstStageFilter Image barrier destination stages
     * \param [in] images Optional list of image handles to restrict slicing to
     * \param [in] imageCount Number of handles in \c images
     * \returns \c true if sliced cleanly, or \c false if unsplittable barriers
     *          require the caller to perform a full flush
     */
    bool flushTrackedStages(
      const Rc<DxvkCommandList>&        list,
            VkPipelineStageFlags2       memDstStageFilter,
            VkPipelineStageFlags2       imgDstStageFilter,
      const VkImage*                    images,
            size_t                      imageCount);

    /**
     * \brief Flushes batched memory and host barriers
     * \param [in] list Command list
     */
    void finalize(
      const Rc<DxvkCommandList>&        list);

    /**
     * \brief Checks whether deferred barriers are pending
     * \returns \c true if any deferred barriers have not been flushed
     */
    bool hasDeferredBarriers() const {
      return (m_deferredMemoryBarrier.srcStageMask | m_deferredMemoryBarrier.dstStageMask) != 0u
          || !m_deferredImageBarriers.empty();
    }

    /**
     * \brief Checks whether deferred memory barriers target any of the given stages
     * \param [in] stages Pipeline stages to check
     * \returns \c true if deferred memory barriers target \c stages
     */
    bool hasDeferredMemoryStages(VkPipelineStageFlags2 stages) const {
      VkPipelineStageFlags2 matchMask = expandStageMatchMask(stages);
      return (m_deferredMemoryBarrier.dstStageMask & matchMask) != 0u;
    }

    /**
     * \brief Checks whether deferred image barriers target any of the given stages
     * \param [in] stages Pipeline stages to check
     * \returns \c true if any deferred image barrier targets \c stages
     */
    bool hasDeferredImageStages(VkPipelineStageFlags2 stages) const {
      VkPipelineStageFlags2 matchMask = expandStageMatchMask(stages);

      for (const auto& b : m_deferredImageBarriers) {
        if (b.dstStageMask & matchMask)
          return true;
      }

      return false;
    }

    /**
     * \brief Checks whether a specific image has deferred barriers for the given stages
     * \param [in] image Image handle
     * \param [in] stages Pipeline stages to check
     * \returns \c true if a deferred barrier for \c image targets \c stages
     */
    bool hasDeferredImageBarrier(
            VkImage                     image,
            VkPipelineStageFlags2       stages) const {
      VkPipelineStageFlags2 matchMask = expandStageMatchMask(stages);

      for (const auto& b : m_deferredImageBarriers) {
        if (b.image == image && (b.dstStageMask & matchMask))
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
      return !m_imageBarriers.empty() || !m_deferredImageBarriers.empty();
    }

    /**
     * \brief Checks whether there are barriers using the given source stages
     * \returns \c true if any barriers use the given source stages
     */
    bool hasPendingStages(VkPipelineStageFlags2 stages) const {
      if ((m_memoryBarrier.srcStageMask | m_deferredMemoryBarrier.srcStageMask) & stages)
        return true;

      for (const auto& b : m_imageBarriers) {
        if (b.srcStageMask & stages)
          return true;
      }

      for (const auto& b : m_deferredImageBarriers) {
        if (b.srcStageMask & stages)
          return true;
      }

      return false;
    }

    /**
     * \brief Checks whether there are barriers using any of the given access flags
     * \returns \c true if any barriers use the given source access flags
     */
    bool hasPendingAccess(VkAccessFlags2 access) const {
      access |= VK_ACCESS_2_MEMORY_WRITE_BIT;

      if ((m_memoryBarrier.srcAccessMask | m_deferredMemoryBarrier.srcAccessMask) & access)
        return true;

      for (const auto& b : m_imageBarriers) {
        if (b.srcAccessMask & access)
          return true;
      }

      for (const auto& b : m_deferredImageBarriers) {
        if (b.srcAccessMask & access)
          return true;
      }

      return false;
    }

    /**
     * \brief Checks whether any pending or deferred write targets the given stages
     * \param [in] memStages Memory barrier destination stages
     * \param [in] imgStages Image barrier destination stages
     * \returns \c true if a write barrier targets any of those stages
     */
    bool hasPendingWriteForStages(
            VkPipelineStageFlags2       memStages,
            VkPipelineStageFlags2       imgStages) const {
      constexpr VkAccessFlags2 WriteMask = vk::AccessWriteMask2 | VK_ACCESS_2_MEMORY_WRITE_BIT;
      VkPipelineStageFlags2 memMatch = expandStageMatchMask(memStages);
      VkPipelineStageFlags2 imgMatch = expandStageMatchMask(imgStages);

      if ((m_memoryBarrier.srcAccessMask & WriteMask) && (m_memoryBarrier.dstStageMask & memMatch))
        return true;

      if ((m_deferredMemoryBarrier.srcAccessMask & WriteMask) && (m_deferredMemoryBarrier.dstStageMask & memMatch))
        return true;

      for (const auto& b : m_imageBarriers) {
        if ((b.srcAccessMask & WriteMask) && (b.dstStageMask & imgMatch))
          return true;
      }

      for (const auto& b : m_deferredImageBarriers) {
        if ((b.srcAccessMask & WriteMask) && (b.dstStageMask & imgMatch))
          return true;
      }

      return false;
    }

    /**
     * \brief Checks whether there are barriers targeting any of the given access flags
     *
     * \param [in] access Access flags to check. Will implicitly also include
     *             checks for memory read/write as necessary.
     * \returns \c true if any barriers use the given source access flags
     */
    bool hasTargetAccess(VkAccessFlags2 access) const {
      if (access & vk::AccessReadMask2) access |= VK_ACCESS_2_MEMORY_READ_BIT;
      if (access & vk::AccessWriteMask2) access |= VK_ACCESS_2_MEMORY_WRITE_BIT;

      if ((m_memoryBarrier.dstAccessMask | m_deferredMemoryBarrier.dstAccessMask) & access)
        return true;

      for (const auto& b : m_imageBarriers) {
        if (b.dstAccessMask & access)
          return true;
      }

      for (const auto& b : m_deferredImageBarriers) {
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

    static VkPipelineStageFlags2 expandStageMatchMask(
            VkPipelineStageFlags2       stages) {
      VkPipelineStageFlags2 matchMask = stages | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

      constexpr VkPipelineStageFlags2 GraphicsStages
        = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT
        | VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT
        | vk::StagePreRasterWriteMask
        | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
        | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
        | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT
        | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

      if (stages & GraphicsStages)
        matchMask |= VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;

      return matchMask;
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

    void addDeferredImageBarrier(
      const VkImageMemoryBarrier2&      barrier);

    void mergeDeferredBarriers();

  };

}
