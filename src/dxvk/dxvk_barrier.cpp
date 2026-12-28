#include "dxvk_barrier.h"
#include "dxvk_device.h"

#include "../util/util_small_vector.h"

namespace dxvk {
  
  DxvkBarrierTracker::DxvkBarrierTracker() {
    // Having an accessible 0 node makes certain things easier to
    // implement and allows us to use 0 as an invalid node index.
    m_nodes.emplace_back();

    // Pre-allocate root nodes for the implicit hash table
    for (uint32_t i = 0; i < 2u * HashTableSize; i++)
      allocateNode();
  }


  DxvkBarrierTracker::~DxvkBarrierTracker() {

  }


  bool DxvkBarrierTracker::findRange(
    const DxvkAddressRange&           range,
          DxvkAccess                  accessType) const {
    uint32_t rootIndex = computeRootIndex(range, accessType);
    uint32_t nodeIndex = findNode(range, rootIndex);

    if (likely(!nodeIndex || range.accessOp == DxvkAccessOp::None))
      return nodeIndex;

    // If we are checking for a specific order-invariant store
    // op, the op must have been the only op used to access the
    // resource, and the tracked range must cover the requested
    // range in its entirety so we can rule out that other parts
    // of the resource have been accessed in a different way.
    const auto& node = m_nodes[nodeIndex];

    if (node.addressRange.accessOp != range.accessOp)
      return true;

    return !node.addressRange.contains(range);
  }


  void DxvkBarrierTracker::insertRange(
    const DxvkAddressRange&           range,
          DxvkAccess                  accessType) {
    // If we can just insert the node with no conflicts,
    // we don't have to do anything.
    uint32_t rootIndex = computeRootIndex(range, accessType);
    uint32_t nodeIndex = insertNode(range, rootIndex);

    if (likely(!nodeIndex))
      return;

    // If there's an existing node and it contains the entire
    // range we want to add already, also don't do anything.
    // If there are conflicting access ops, reset it.
    auto& node = m_nodes[nodeIndex];

    if (node.addressRange.accessOp != range.accessOp)
      node.addressRange.accessOp = DxvkAccessOp::None;

    if (node.addressRange.contains(range))
      return;

    // Otherwise, check if there are any other overlapping ranges.
    // If that is not the case, simply update the range we found.
    bool hasOverlap = false;

    if (range.rangeStart < node.addressRange.rangeStart) {
      DxvkAddressRange testRange;
      testRange.resource = range.resource;
      testRange.rangeStart = range.rangeStart;
      testRange.rangeEnd = node.addressRange.rangeStart - 1u;

      hasOverlap = findNode(testRange, rootIndex);
    }

    if (range.rangeEnd > node.addressRange.rangeEnd && !hasOverlap) {
      DxvkAddressRange testRange;
      testRange.resource = range.resource;
      testRange.rangeStart = node.addressRange.rangeEnd + 1u;
      testRange.rangeEnd = range.rangeEnd;

      hasOverlap = findNode(testRange, rootIndex);
    }

    if (!hasOverlap) {
      node.addressRange.rangeStart = std::min(node.addressRange.rangeStart, range.rangeStart);
      node.addressRange.rangeEnd = std::max(node.addressRange.rangeEnd, range.rangeEnd);
      return;
    }

    // If there are multiple ranges overlapping the one being
    // inserted, remove them all and insert the merged range.
    DxvkAddressRange mergedRange = range;

    while (nodeIndex) {
      auto& node = m_nodes[nodeIndex];
      mergedRange.rangeStart = std::min(mergedRange.rangeStart, node.addressRange.rangeStart);
      mergedRange.rangeEnd = std::max(mergedRange.rangeEnd, node.addressRange.rangeEnd);

      if (mergedRange.accessOp != node.addressRange.accessOp)
        mergedRange.accessOp = DxvkAccessOp::None;

      removeNode(nodeIndex, rootIndex);

      nodeIndex = findNode(range, rootIndex);
    }

    insertNode(mergedRange, rootIndex);
  }


  void DxvkBarrierTracker::clear() {
    m_rootMaskValid = 0u;

    while (m_rootMaskSubtree) {
      // Free subtrees if any, but keep the root node intact
      uint32_t rootIndex = bit::tzcnt(m_rootMaskSubtree) + 1u;

      auto& root = m_nodes[rootIndex];

      if (root.header) {
        freeNode(root.child(0));
        freeNode(root.child(1));

        root.header = 0u;
      }

      m_rootMaskSubtree &= m_rootMaskSubtree - 1u;
    }
  }


  uint32_t DxvkBarrierTracker::allocateNode() {
    if (!m_free.empty()) {
      uint32_t nodeIndex = m_free.back();
      m_free.pop_back();

      // Free any subtree that the node might still have
      auto& node = m_nodes[nodeIndex];
      freeNode(node.child(0));
      freeNode(node.child(1));

      node.header = 0u;
      return nodeIndex;
    } else {
      // Allocate entirely new node in the array
      uint32_t nodeIndex = m_nodes.size();
      m_nodes.emplace_back();
      return nodeIndex;
    }
  }


  void DxvkBarrierTracker::freeNode(uint32_t node) {
    if (node)
      m_free.push_back(node);
  }


  uint32_t DxvkBarrierTracker::findNode(
    const DxvkAddressRange&           range,
          uint32_t                    rootIndex) const {
    // Check if the given root is valid at all
    uint64_t rootBit = uint64_t(1u) << (rootIndex - 1u);

    if (!(m_rootMaskValid & rootBit))
      return false;

    // Traverse search tree normally
    uint32_t nodeIndex = rootIndex;

    while (nodeIndex) {
      auto& node = m_nodes[nodeIndex];

      if (node.addressRange.overlaps(range))
        return nodeIndex;

      nodeIndex = node.child(uint32_t(node.addressRange.lt(range)));
    }

    return 0u;
  }


  uint32_t DxvkBarrierTracker::insertNode(
    const DxvkAddressRange&           range,
          uint32_t                    rootIndex) {
    // Check if the given root is valid at all
    uint64_t rootBit = uint64_t(1u) << (rootIndex - 1u);

    if (!(m_rootMaskValid & rootBit)) {
      m_rootMaskValid |= rootBit;

      // Update root node as necessary. Also reset
      // its red-ness if we set it during deletion.
      auto& node = m_nodes[rootIndex];
      node.header = 0;
      node.addressRange = range;
      return 0;
    } else {
      // Traverse tree and abort if we find any range
      // overlapping the one we're trying to insert.
      uint32_t parentIndex = rootIndex;
      uint32_t childIndex = 0u;

      while (true) {
        auto& parent = m_nodes[parentIndex];

        if (parent.addressRange.overlaps(range))
          return parentIndex;

        childIndex = parent.addressRange.lt(range);

        if (!parent.child(childIndex))
          break;

        parentIndex = parent.child(childIndex);
      }

      // Create and insert new node into the tree
      uint32_t nodeIndex = allocateNode();

      auto& parent = m_nodes[parentIndex];
      parent.setChild(childIndex, nodeIndex);

      auto& node = m_nodes[nodeIndex];
      node.setRed(true);
      node.setParent(parentIndex);
      node.addressRange = range;

      // Only do the fixup to maintain red-black properties if
      // we haven't marked the root node as red in a deletion.
      if (parentIndex != rootIndex && !m_nodes[rootIndex].isRed())
        rebalancePostInsert(nodeIndex, rootIndex);

      m_rootMaskSubtree |= rootBit;
      return 0u;
    }
  }


  void DxvkBarrierTracker::removeNode(
          uint32_t                    nodeIndex,
          uint32_t                    rootIndex) {
    auto& node = m_nodes[nodeIndex];

    uint32_t l = node.child(0);
    uint32_t r = node.child(1);

    if (l && r) {
      // Both children are valid. Take the payload from the smallest
      // node in the right subtree and delete that node instead.
      uint32_t childIndex = r;

      while (m_nodes[childIndex].child(0))
        childIndex = m_nodes[childIndex].child(0);

      node.addressRange = m_nodes[childIndex].addressRange;
      removeNode(childIndex, rootIndex);
    } else {
      // Deletion is expected to be exceptionally rare, to the point of
      // being irrelevant in practice since it can only ever happen if an
      // app reads multiple disjoint blocks of a resource and then reads
      // another range covering multiple of those blocks again. Instead
      // of implementing a complex post-delete fixup, mark the root as
      // red and allow the tree to go unbalanced until the next reset.
      if (!node.isRed() && (nodeIndex != rootIndex))
        m_nodes[rootIndex].setRed(true);

      // We're deleting the a node with one or no children. To avoid
      // special-casing the root node, copy the child node to it and
      // update links as necessary.
      uint32_t childIndex = std::max(l, r);
      uint32_t parentIndex = node.parent();

      if (childIndex) {
        auto& child = m_nodes[childIndex];

        uint32_t cl = child.child(0);
        uint32_t cr = child.child(1);

        node.setChild(0, cl);
        node.setChild(1, cr);

        if (nodeIndex != rootIndex)
          node.setRed(child.isRed());

        node.addressRange = child.addressRange;

        if (cl) m_nodes[cl].setParent(nodeIndex);
        if (cr) m_nodes[cr].setParent(nodeIndex);

        child.header = 0u;
        freeNode(childIndex);
      } else if (nodeIndex != rootIndex) {
        // Removing leaf node, update parent link and move on.
        auto& parent = m_nodes[parentIndex];

        uint32_t which = uint32_t(parent.child(1) == nodeIndex);
        parent.setChild(which, 0u);

        node.header = 0;
        freeNode(nodeIndex);
      } else {
        // Removing root with no children, mark tree as invalid
        uint64_t rootBit = uint64_t(1u) << (rootIndex - 1u);

        m_rootMaskSubtree &= ~rootBit;
        m_rootMaskValid &= ~rootBit;
      }
    }
  }


  void DxvkBarrierTracker::rebalancePostInsert(
          uint32_t                    nodeIndex,
          uint32_t                    rootIndex) {
    while (nodeIndex != rootIndex) {
      auto& node = m_nodes[nodeIndex];
      auto& p = m_nodes[node.parent()];

      if (!p.isRed())
        break;

      auto& g = m_nodes[p.parent()];

      if (g.child(1) == node.parent()) {
        auto& u = m_nodes[g.child(0)];

        if (g.child(0) && u.isRed()) {
          g.setRed(true);
          u.setRed(false);
          p.setRed(false);

          nodeIndex = p.parent();
        } else {
          if (p.child(0) == nodeIndex)
            rotateRight(node.parent(), rootIndex);

          p.setRed(false);
          g.setRed(true);

          rotateLeft(p.parent(), rootIndex);
        }
      } else {
        auto& u = m_nodes[g.child(1)];

        if (g.child(1) && u.isRed()) {
          g.setRed(true);
          u.setRed(false);
          p.setRed(false);

          nodeIndex = p.parent();
        } else {
          if (p.child(1) == nodeIndex)
            rotateLeft(node.parent(), rootIndex);

          p.setRed(false);
          g.setRed(true);

          rotateRight(p.parent(), rootIndex);
        }
      }
    }

    m_nodes[rootIndex].setRed(false);
  }


  void DxvkBarrierTracker::rotateLeft(
          uint32_t                    nodeIndex,
          uint32_t                    rootIndex) {
    // This implements rotations in such a way that the node to
    // rotate around does not move. This is important to avoid
    // having a special case for the root node, and avoids having
    // to access the parent or special-case the root node.
    auto& node = m_nodes[nodeIndex];

    auto l = node.child(0);
    auto r = node.child(1);

    auto rl = m_nodes[r].child(0);
    auto rr = m_nodes[r].child(1);

    m_nodes[l].setParent(r);

    bool isRed = m_nodes[r].isRed();
    m_nodes[r].setRed(node.isRed());
    m_nodes[r].setChild(0, l);
    m_nodes[r].setChild(1, rl);

    m_nodes[rr].setParent(nodeIndex);

    node.setRed(isRed && nodeIndex != rootIndex);
    node.setChild(0, r);
    node.setChild(1, rr);

    std::swap(node.addressRange, m_nodes[r].addressRange);
  }


  void DxvkBarrierTracker::rotateRight(
          uint32_t                    nodeIndex,
          uint32_t                    rootIndex) {
    auto& node = m_nodes[nodeIndex];

    auto l = node.child(0);
    auto r = node.child(1);

    auto ll = m_nodes[l].child(0);
    auto lr = m_nodes[l].child(1);

    m_nodes[r].setParent(l);

    bool isRed = m_nodes[l].isRed();
    m_nodes[l].setRed(node.isRed());
    m_nodes[l].setChild(0, lr);
    m_nodes[l].setChild(1, r);

    m_nodes[ll].setParent(nodeIndex);

    node.setRed(isRed && nodeIndex != rootIndex);
    node.setChild(0, ll);
    node.setChild(1, l);

    std::swap(node.addressRange, m_nodes[l].addressRange);
  }



  DxvkBarrierBatch::DxvkBarrierBatch(const DxvkDevice& device, DxvkCmdBuffer cmdBuffer)
  : m_cmdBuffer(cmdBuffer), m_keepImageBarriers(device.perfHints().preferRenderPassOps) { }


  DxvkBarrierBatch::~DxvkBarrierBatch() {

  }


  void DxvkBarrierBatch::addMemoryBarrier(
    const VkMemoryBarrier2&           barrier) {
    if (unlikely(barrier.dstAccessMask & vk::AccessHostMask)) {
      m_hostSrcStages |= barrier.srcStageMask & vk::StageDeviceMask;
      m_hostDstAccess |= barrier.dstAccessMask & vk::AccessHostMask;
    }

    m_memoryBarrier.srcStageMask |= barrier.srcStageMask & vk::StageDeviceMask;
    m_memoryBarrier.srcAccessMask |= barrier.srcAccessMask & vk::AccessWriteMask2;
    m_memoryBarrier.dstStageMask |= barrier.dstStageMask & vk::StageDeviceMask;
    m_memoryBarrier.dstAccessMask |= barrier.dstAccessMask & vk::AccessDeviceMask2;
  }


  void DxvkBarrierBatch::addImageBarrier(
    const VkImageMemoryBarrier2&      barrier) {
    if (unlikely(barrier.dstAccessMask & vk::AccessHostMask)) {
      m_hostSrcStages |= barrier.srcStageMask & vk::StageDeviceMask;
      m_hostDstAccess |= barrier.dstAccessMask & vk::AccessHostMask;
    }

    VkPipelineStageFlags2 srcStages = barrier.srcStageMask & vk::StageDeviceMask;
    VkAccessFlags2 srcAccess = barrier.srcAccessMask & vk::AccessWriteMask2;
    VkPipelineStageFlags2 dstStages = barrier.dstStageMask & vk::StageDeviceMask;
    VkAccessFlags2 dstAccess = barrier.dstAccessMask & vk::AccessDeviceMask2;

    bool needsImageBarrier = barrier.oldLayout != barrier.newLayout
                          || barrier.srcQueueFamilyIndex != barrier.dstQueueFamilyIndex;

    if (!needsImageBarrier && m_keepImageBarriers) {
      // Preserve per-image barriers for writes, memory visibility dependencies,
      // and pre-raster stage targets so tilers keep storage-image cache flushes
      // and per-image vertex/tiling overlap. Same-layout execution-only WAR
      // barriers without pre-raster targets collapse safely into the memory
      // barrier, keeping imageMemoryBarrierCount at zero for compute fast paths.
      needsImageBarrier = (srcAccess != 0u)
                       || (dstAccess != 0u)
                       || ((dstStages & vk::StagePreRasterWriteMask) != 0u);
    }

    if (needsImageBarrier) {
      if (barrier.oldLayout == barrier.newLayout
       && barrier.srcQueueFamilyIndex == barrier.dstQueueFamilyIndex) {
        for (size_t i = m_imageBarriers.size(); i > 0u; i--) {
          auto& existing = m_imageBarriers[i - 1u];

          if (existing.image != barrier.image)
            continue;

          // Never merge across an intervening layout or queue transition on the same image.
          if (existing.oldLayout != existing.newLayout
           || existing.srcQueueFamilyIndex != existing.dstQueueFamilyIndex)
            break;

          if (existing.oldLayout == barrier.oldLayout
           && existing.newLayout == barrier.newLayout
           && existing.srcQueueFamilyIndex == barrier.srcQueueFamilyIndex
           && existing.dstQueueFamilyIndex == barrier.dstQueueFamilyIndex
           && existing.subresourceRange.aspectMask == barrier.subresourceRange.aspectMask
           && existing.subresourceRange.baseMipLevel == barrier.subresourceRange.baseMipLevel
           && existing.subresourceRange.levelCount == barrier.subresourceRange.levelCount
           && existing.subresourceRange.baseArrayLayer == barrier.subresourceRange.baseArrayLayer
           && existing.subresourceRange.layerCount == barrier.subresourceRange.layerCount) {
            existing.srcStageMask |= srcStages;
            existing.srcAccessMask |= srcAccess;
            existing.dstStageMask |= dstStages;
            existing.dstAccessMask |= dstAccess;
            return;
          }
        }
      }

      auto& entry = m_imageBarriers.emplace_back(barrier);

      entry.srcStageMask = srcStages;
      entry.srcAccessMask = srcAccess;
      entry.dstStageMask = dstStages;
      entry.dstAccessMask = dstAccess;
    } else {
      m_memoryBarrier.srcStageMask |= srcStages;
      m_memoryBarrier.srcAccessMask |= srcAccess;
      m_memoryBarrier.dstStageMask |= dstStages;
      m_memoryBarrier.dstAccessMask |= dstAccess;
    }
  }


  void DxvkBarrierBatch::flush(
    const Rc<DxvkCommandList>&        list) {
    mergeDeferredBarriers();

    VkDependencyInfo depInfo = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };

    if (m_memoryBarrier.srcStageMask | m_memoryBarrier.dstStageMask) {
      depInfo.memoryBarrierCount = 1;
      depInfo.pMemoryBarriers = &m_memoryBarrier;
    }

    if (!m_imageBarriers.empty()) {
      depInfo.imageMemoryBarrierCount = m_imageBarriers.size();
      depInfo.pImageMemoryBarriers = m_imageBarriers.data();
    }

    if (!(depInfo.memoryBarrierCount | depInfo.imageMemoryBarrierCount))
      return;

    list->cmdPipelineBarrier(m_cmdBuffer, &depInfo);

    m_memoryBarrier.srcStageMask = 0u;
    m_memoryBarrier.srcAccessMask = 0u;
    m_memoryBarrier.dstStageMask = 0u;
    m_memoryBarrier.dstAccessMask = 0u;

    m_imageBarriers.clear();
  }


  static void addMergedImageBarrier(
          small_vector<VkImageMemoryBarrier2, 8u>& list,
    const VkImageMemoryBarrier2&        barrier) {
    for (auto& existing : list) {
      if (existing.image == barrier.image
       && existing.oldLayout == barrier.oldLayout
       && existing.newLayout == barrier.newLayout
       && existing.srcQueueFamilyIndex == barrier.srcQueueFamilyIndex
       && existing.dstQueueFamilyIndex == barrier.dstQueueFamilyIndex
       && existing.subresourceRange.aspectMask == barrier.subresourceRange.aspectMask
       && existing.subresourceRange.baseMipLevel == barrier.subresourceRange.baseMipLevel
       && existing.subresourceRange.levelCount == barrier.subresourceRange.levelCount
       && existing.subresourceRange.baseArrayLayer == barrier.subresourceRange.baseArrayLayer
       && existing.subresourceRange.layerCount == barrier.subresourceRange.layerCount) {
        existing.srcStageMask |= barrier.srcStageMask;
        existing.srcAccessMask |= barrier.srcAccessMask;
        existing.dstStageMask |= barrier.dstStageMask;
        existing.dstAccessMask |= barrier.dstAccessMask;
        return;
      }
    }

    list.push_back(barrier);
  }


  static void extractMemorySliceInPlace(
          VkMemoryBarrier2&             source,
          VkPipelineStageFlags2         dstStageFilter,
          VkMemoryBarrier2&             emitMemory) {
    VkPipelineStageFlags2 sliceDst = source.dstStageMask & dstStageFilter;

    if (!sliceDst)
      return;

    emitMemory.srcStageMask |= source.srcStageMask;
    emitMemory.srcAccessMask |= source.srcAccessMask;
    emitMemory.dstStageMask |= sliceDst;
    emitMemory.dstAccessMask |= vk::filterAccessForStages(sliceDst, source.dstAccessMask);

    source.dstStageMask &= ~sliceDst;
    source.dstAccessMask = vk::filterAccessForStages(source.dstStageMask, source.dstAccessMask);

    if (!source.dstStageMask) {
      source.srcStageMask = 0u;
      source.srcAccessMask = 0u;
    }
  }


  static void extractImageSliceInPlace(
          std::vector<VkImageMemoryBarrier2>& source,
          VkPipelineStageFlags2         dstStageFilter,
    const VkImage*                      images,
          size_t                        imageCount,
          VkMemoryBarrier2&             emitMemory,
          small_vector<VkImageMemoryBarrier2, 8u>& emitImages) {
    if (source.empty() || !dstStageFilter)
      return;

    size_t dstIndex = 0u;

    for (size_t srcIndex = 0u; srcIndex < source.size(); srcIndex++) {
      auto& entry = source[srcIndex];

      bool matches = !images;
      for (size_t i = 0u; !matches && i < imageCount; i++)
        matches = images[i] == entry.image;

      if (matches && (entry.dstStageMask & dstStageFilter)) {
        VkPipelineStageFlags2 sliceDst = entry.dstStageMask & dstStageFilter;
        VkAccessFlags2 sliceAccess = vk::filterAccessForStages(sliceDst, entry.dstAccessMask);

        if (entry.srcAccessMask || sliceAccess || (sliceDst & vk::StagePreRasterWriteMask)) {
          VkImageMemoryBarrier2 emitImg = entry;
          emitImg.dstStageMask = sliceDst;
          emitImg.dstAccessMask = sliceAccess;
          addMergedImageBarrier(emitImages, emitImg);
        } else {
          emitMemory.srcStageMask |= entry.srcStageMask;
          emitMemory.dstStageMask |= sliceDst;
        }

        entry.dstStageMask &= ~sliceDst;
        entry.dstAccessMask = vk::filterAccessForStages(entry.dstStageMask, entry.dstAccessMask);
      }

      if (entry.dstStageMask) {
        if (dstIndex < srcIndex)
          source[dstIndex] = entry;
        dstIndex += 1u;
      }
    }

    source.resize(dstIndex);
  }


  static VkPipelineStageFlags2 lookupImageStageFilter(
          VkImage                       image,
    const DxvkImageStageFilter*         imageFilters,
          size_t                        imageFilterCount) {
    VkPipelineStageFlags2 stages = 0u;

    for (size_t i = 0u; i < imageFilterCount; i++) {
      if (imageFilters[i].image == image)
        stages |= imageFilters[i].dstStages;
    }

    return stages;
  }


  static void extractFilteredImageSlicesInPlace(
          std::vector<VkImageMemoryBarrier2>& source,
    const DxvkImageStageFilter*         imageFilters,
          size_t                        imageFilterCount,
          VkMemoryBarrier2&             emitMemory,
          small_vector<VkImageMemoryBarrier2, 8u>& emitImages) {
    if (source.empty() || !imageFilterCount)
      return;

    size_t dstIndex = 0u;

    for (size_t srcIndex = 0u; srcIndex < source.size(); srcIndex++) {
      auto& entry = source[srcIndex];

      VkPipelineStageFlags2 filterStages =
        lookupImageStageFilter(entry.image, imageFilters, imageFilterCount);

      if (filterStages && (entry.dstStageMask & filterStages)) {
        VkPipelineStageFlags2 sliceDst = entry.dstStageMask & filterStages;
        VkAccessFlags2 sliceAccess = vk::filterAccessForStages(sliceDst, entry.dstAccessMask);

        if (entry.srcAccessMask || sliceAccess || (sliceDst & vk::StagePreRasterWriteMask)) {
          VkImageMemoryBarrier2 emitImg = entry;
          emitImg.dstStageMask = sliceDst;
          emitImg.dstAccessMask = sliceAccess;
          addMergedImageBarrier(emitImages, emitImg);
        } else {
          emitMemory.srcStageMask |= entry.srcStageMask;
          emitMemory.dstStageMask |= sliceDst;
        }

        entry.dstStageMask &= ~sliceDst;
        entry.dstAccessMask = vk::filterAccessForStages(entry.dstStageMask, entry.dstAccessMask);
      }

      if (entry.dstStageMask) {
        if (dstIndex < srcIndex)
          source[dstIndex] = entry;
        dstIndex += 1u;
      }
    }

    source.resize(dstIndex);
  }


  void DxvkBarrierBatch::flushStages(
    const Rc<DxvkCommandList>&        list,
          VkPipelineStageFlags2       memDstStageFilter,
          VkPipelineStageFlags2       imgDstStageFilter) {
    // Layout transitions, queue ownership transfers, and catch-all stage masks
    // cannot be partitioned cleanly into a narrowed slice.
    if (unlikely(hasUnsplittableBarriers(memDstStageFilter, imgDstStageFilter, nullptr, 0u))) {
      flush(list);
      return;
    }

    VkMemoryBarrier2 emitMemory = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    small_vector<VkImageMemoryBarrier2, 8u> emitImages;

    // Extract any previously deferred stages that now match the requested filters
    extractMemorySliceInPlace(m_deferredMemoryBarrier, memDstStageFilter, emitMemory);
    extractImageSliceInPlace(m_deferredImageBarriers, imgDstStageFilter, nullptr, 0u, emitMemory, emitImages);

    // Split pending memory barrier into active slice and deferred remainder
    if (m_memoryBarrier.srcStageMask | m_memoryBarrier.dstStageMask) {
      VkPipelineStageFlags2 sliceDst = m_memoryBarrier.dstStageMask & memDstStageFilter;
      VkPipelineStageFlags2 remDst = m_memoryBarrier.dstStageMask & ~memDstStageFilter;

      if (sliceDst) {
        emitMemory.srcStageMask |= m_memoryBarrier.srcStageMask;
        emitMemory.srcAccessMask |= m_memoryBarrier.srcAccessMask;
        emitMemory.dstStageMask |= sliceDst;
        emitMemory.dstAccessMask |= vk::filterAccessForStages(sliceDst, m_memoryBarrier.dstAccessMask);
      }

      if (remDst) {
        m_deferredMemoryBarrier.srcStageMask |= m_memoryBarrier.srcStageMask;
        m_deferredMemoryBarrier.srcAccessMask |= m_memoryBarrier.srcAccessMask;
        m_deferredMemoryBarrier.dstStageMask |= remDst;
        m_deferredMemoryBarrier.dstAccessMask |= vk::filterAccessForStages(remDst, m_memoryBarrier.dstAccessMask);
      }

      m_memoryBarrier.srcStageMask = 0u;
      m_memoryBarrier.srcAccessMask = 0u;
      m_memoryBarrier.dstStageMask = 0u;
      m_memoryBarrier.dstAccessMask = 0u;
    }

    // Split pending image barriers into active slice and deferred remainder
    for (const auto& entry : m_imageBarriers) {
      VkPipelineStageFlags2 sliceDst = entry.dstStageMask & imgDstStageFilter;
      VkPipelineStageFlags2 remDst = entry.dstStageMask & ~imgDstStageFilter;

      if (sliceDst) {
        VkAccessFlags2 sliceAccess = vk::filterAccessForStages(sliceDst, entry.dstAccessMask);

        if (entry.srcAccessMask || sliceAccess || (sliceDst & vk::StagePreRasterWriteMask)) {
          VkImageMemoryBarrier2 emitImg = entry;
          emitImg.dstStageMask = sliceDst;
          emitImg.dstAccessMask = sliceAccess;
          addMergedImageBarrier(emitImages, emitImg);
        } else {
          emitMemory.srcStageMask |= entry.srcStageMask;
          emitMemory.dstStageMask |= sliceDst;
        }
      }

      if (remDst) {
        VkImageMemoryBarrier2 remImg = entry;
        remImg.dstStageMask = remDst;
        remImg.dstAccessMask = vk::filterAccessForStages(remDst, entry.dstAccessMask);
        addDeferredImageBarrier(remImg);
      }
    }

    m_imageBarriers.clear();

    VkDependencyInfo depInfo = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };

    if (emitMemory.srcStageMask | emitMemory.dstStageMask) {
      depInfo.memoryBarrierCount = 1;
      depInfo.pMemoryBarriers = &emitMemory;
    }

    if (!emitImages.empty()) {
      depInfo.imageMemoryBarrierCount = emitImages.size();
      depInfo.pImageMemoryBarriers = emitImages.data();
    }

    if (!(depInfo.memoryBarrierCount | depInfo.imageMemoryBarrierCount))
      return;

    list->cmdPipelineBarrier(m_cmdBuffer, &depInfo);
  }


  void DxvkBarrierBatch::flushStages(
    const Rc<DxvkCommandList>&        list,
          VkPipelineStageFlags2       memDstStageFilter,
    const DxvkImageStageFilter*       imageFilters,
          size_t                      imageFilterCount) {
    if (unlikely(hasUnsplittableBarriers(memDstStageFilter, imageFilters, imageFilterCount))) {
      flush(list);
      return;
    }

    VkMemoryBarrier2 emitMemory = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    small_vector<VkImageMemoryBarrier2, 8u> emitImages;

    extractMemorySliceInPlace(m_deferredMemoryBarrier, memDstStageFilter, emitMemory);
    extractFilteredImageSlicesInPlace(m_deferredImageBarriers, imageFilters, imageFilterCount, emitMemory, emitImages);

    if (m_memoryBarrier.srcStageMask | m_memoryBarrier.dstStageMask) {
      VkPipelineStageFlags2 sliceDst = m_memoryBarrier.dstStageMask & memDstStageFilter;
      VkPipelineStageFlags2 remDst = m_memoryBarrier.dstStageMask & ~memDstStageFilter;

      if (sliceDst) {
        emitMemory.srcStageMask |= m_memoryBarrier.srcStageMask;
        emitMemory.srcAccessMask |= m_memoryBarrier.srcAccessMask;
        emitMemory.dstStageMask |= sliceDst;
        emitMemory.dstAccessMask |= vk::filterAccessForStages(sliceDst, m_memoryBarrier.dstAccessMask);
      }

      if (remDst) {
        m_deferredMemoryBarrier.srcStageMask |= m_memoryBarrier.srcStageMask;
        m_deferredMemoryBarrier.srcAccessMask |= m_memoryBarrier.srcAccessMask;
        m_deferredMemoryBarrier.dstStageMask |= remDst;
        m_deferredMemoryBarrier.dstAccessMask |= vk::filterAccessForStages(remDst, m_memoryBarrier.dstAccessMask);
      }

      m_memoryBarrier.srcStageMask = 0u;
      m_memoryBarrier.srcAccessMask = 0u;
      m_memoryBarrier.dstStageMask = 0u;
      m_memoryBarrier.dstAccessMask = 0u;
    }

    for (const auto& entry : m_imageBarriers) {
      VkPipelineStageFlags2 filterStages =
        lookupImageStageFilter(entry.image, imageFilters, imageFilterCount);
      VkPipelineStageFlags2 sliceDst = entry.dstStageMask & filterStages;
      VkPipelineStageFlags2 remDst = entry.dstStageMask & ~filterStages;

      if (sliceDst) {
        VkAccessFlags2 sliceAccess = vk::filterAccessForStages(sliceDst, entry.dstAccessMask);

        if (entry.srcAccessMask || sliceAccess || (sliceDst & vk::StagePreRasterWriteMask)) {
          VkImageMemoryBarrier2 emitImg = entry;
          emitImg.dstStageMask = sliceDst;
          emitImg.dstAccessMask = sliceAccess;
          addMergedImageBarrier(emitImages, emitImg);
        } else {
          emitMemory.srcStageMask |= entry.srcStageMask;
          emitMemory.dstStageMask |= sliceDst;
        }
      }

      if (remDst) {
        VkImageMemoryBarrier2 remImg = entry;
        remImg.dstStageMask = remDst;
        remImg.dstAccessMask = vk::filterAccessForStages(remDst, entry.dstAccessMask);
        addDeferredImageBarrier(remImg);
      }
    }

    m_imageBarriers.clear();

    VkDependencyInfo depInfo = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };

    if (emitMemory.srcStageMask | emitMemory.dstStageMask) {
      depInfo.memoryBarrierCount = 1;
      depInfo.pMemoryBarriers = &emitMemory;
    }

    if (!emitImages.empty()) {
      depInfo.imageMemoryBarrierCount = emitImages.size();
      depInfo.pImageMemoryBarriers = emitImages.data();
    }

    if (!(depInfo.memoryBarrierCount | depInfo.imageMemoryBarrierCount))
      return;

    list->cmdPipelineBarrier(m_cmdBuffer, &depInfo);
  }


  bool DxvkBarrierBatch::flushTrackedStages(
    const Rc<DxvkCommandList>&        list,
          VkPipelineStageFlags2       memDstStageFilter,
          VkPipelineStageFlags2       imgDstStageFilter,
    const VkImage*                    images,
          size_t                      imageCount) {
    if (unlikely(hasUnsplittableBarriers(memDstStageFilter, imgDstStageFilter, images, imageCount)))
      return false;

    VkMemoryBarrier2 emitMemory = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    small_vector<VkImageMemoryBarrier2, 8u> emitImages;

    extractMemorySliceInPlace(m_deferredMemoryBarrier, memDstStageFilter, emitMemory);
    extractMemorySliceInPlace(m_memoryBarrier, memDstStageFilter, emitMemory);

    extractImageSliceInPlace(m_deferredImageBarriers, imgDstStageFilter, images, imageCount, emitMemory, emitImages);
    extractImageSliceInPlace(m_imageBarriers, imgDstStageFilter, images, imageCount, emitMemory, emitImages);

    VkDependencyInfo depInfo = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };

    if (emitMemory.srcStageMask | emitMemory.dstStageMask) {
      depInfo.memoryBarrierCount = 1;
      depInfo.pMemoryBarriers = &emitMemory;
    }

    if (!emitImages.empty()) {
      depInfo.imageMemoryBarrierCount = emitImages.size();
      depInfo.pImageMemoryBarriers = emitImages.data();
    }

    if (depInfo.memoryBarrierCount | depInfo.imageMemoryBarrierCount)
      list->cmdPipelineBarrier(m_cmdBuffer, &depInfo);

    return true;
  }


  bool DxvkBarrierBatch::flushDeferredStages(
    const Rc<DxvkCommandList>&        list,
          VkPipelineStageFlags2       memDstStageFilter,
          VkPipelineStageFlags2       imgDstStageFilter,
    const VkImage*                    images,
          size_t                      imageCount) {
    if (unlikely(hasUnsplittableDeferredBarriers(memDstStageFilter, imgDstStageFilter, images, imageCount)))
      return false;

    VkMemoryBarrier2 emitMemory = { VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    small_vector<VkImageMemoryBarrier2, 8u> emitImages;

    extractMemorySliceInPlace(m_deferredMemoryBarrier, memDstStageFilter, emitMemory);

    if (imgDstStageFilter)
      extractImageSliceInPlace(m_deferredImageBarriers, imgDstStageFilter, images, imageCount, emitMemory, emitImages);

    VkDependencyInfo depInfo = { VK_STRUCTURE_TYPE_DEPENDENCY_INFO };

    if (emitMemory.srcStageMask | emitMemory.dstStageMask) {
      depInfo.memoryBarrierCount = 1;
      depInfo.pMemoryBarriers = &emitMemory;
    }

    if (!emitImages.empty()) {
      depInfo.imageMemoryBarrierCount = emitImages.size();
      depInfo.pImageMemoryBarriers = emitImages.data();
    }

    if (depInfo.memoryBarrierCount | depInfo.imageMemoryBarrierCount)
      list->cmdPipelineBarrier(m_cmdBuffer, &depInfo);

    return true;
  }


  void DxvkBarrierBatch::finalize(
    const Rc<DxvkCommandList>&        list) {
    if (m_hostDstAccess) {
      m_memoryBarrier.srcStageMask |= m_hostSrcStages;
      m_memoryBarrier.dstStageMask |= VK_PIPELINE_STAGE_2_HOST_BIT;
      m_memoryBarrier.dstAccessMask |= m_hostDstAccess;

      m_hostSrcStages = 0u;
      m_hostDstAccess = 0u;
    }

    flush(list);
  }


  bool DxvkBarrierBatch::hasUnsplittableBarriers(
          VkPipelineStageFlags2       memDstStageFilter,
          VkPipelineStageFlags2       imgDstStageFilter,
    const VkImage*                    images,
          size_t                      imageCount) const {
    VkPipelineStageFlags2 memUnsplittable = expandStageMatchMask(memDstStageFilter) & ~memDstStageFilter;
    VkPipelineStageFlags2 imgUnsplittable = expandStageMatchMask(imgDstStageFilter) & ~imgDstStageFilter;

    if ((m_memoryBarrier.dstStageMask | m_deferredMemoryBarrier.dstStageMask) & memUnsplittable)
      return true;

    auto isUnsplittable = [imgUnsplittable, images, imageCount] (const VkImageMemoryBarrier2& b) {
      if (!matchesImageFilter(b.image, images, imageCount))
        return false;

      return b.oldLayout != b.newLayout
          || b.srcQueueFamilyIndex != b.dstQueueFamilyIndex
          || (b.dstStageMask & imgUnsplittable) != 0u;
    };

    for (const auto& b : m_imageBarriers) {
      if (isUnsplittable(b))
        return true;
    }

    for (const auto& b : m_deferredImageBarriers) {
      if (isUnsplittable(b))
        return true;
    }

    return false;
  }


  bool DxvkBarrierBatch::hasUnsplittableBarriers(
          VkPipelineStageFlags2       memDstStageFilter,
    const DxvkImageStageFilter*       imageFilters,
          size_t                      imageFilterCount) const {
    VkPipelineStageFlags2 memUnsplittable = expandStageMatchMask(memDstStageFilter) & ~memDstStageFilter;

    if ((m_memoryBarrier.dstStageMask | m_deferredMemoryBarrier.dstStageMask) & memUnsplittable)
      return true;

    auto isUnsplittable = [imageFilters, imageFilterCount] (const VkImageMemoryBarrier2& b) {
      if (b.oldLayout != b.newLayout || b.srcQueueFamilyIndex != b.dstQueueFamilyIndex)
        return true;

      VkPipelineStageFlags2 filterStages =
        lookupImageStageFilter(b.image, imageFilters, imageFilterCount);

      if (!filterStages)
        return false;

      VkPipelineStageFlags2 imgUnsplittable = expandStageMatchMask(filterStages) & ~filterStages;
      return (b.dstStageMask & imgUnsplittable) != 0u;
    };

    for (const auto& b : m_imageBarriers) {
      if (isUnsplittable(b))
        return true;
    }

    for (const auto& b : m_deferredImageBarriers) {
      if (isUnsplittable(b))
        return true;
    }

    return false;
  }


  bool DxvkBarrierBatch::hasUnsplittableDeferredBarriers(
          VkPipelineStageFlags2       memDstStageFilter,
          VkPipelineStageFlags2       imgDstStageFilter,
    const VkImage*                    images,
          size_t                      imageCount) const {
    VkPipelineStageFlags2 memUnsplittable = expandStageMatchMask(memDstStageFilter) & ~memDstStageFilter;

    if (m_deferredMemoryBarrier.dstStageMask & memUnsplittable)
      return true;

    if (!imgDstStageFilter)
      return false;

    VkPipelineStageFlags2 imgUnsplittable = expandStageMatchMask(imgDstStageFilter) & ~imgDstStageFilter;

    for (const auto& b : m_deferredImageBarriers) {
      if (!matchesImageFilter(b.image, images, imageCount))
        continue;

      if (b.oldLayout != b.newLayout
       || b.srcQueueFamilyIndex != b.dstQueueFamilyIndex
       || (b.dstStageMask & imgUnsplittable) != 0u)
        return true;
    }

    return false;
  }


  void DxvkBarrierBatch::addDeferredImageBarrier(
    const VkImageMemoryBarrier2&      barrier) {
    for (auto& existing : m_deferredImageBarriers) {
      if (existing.image == barrier.image
       && existing.oldLayout == barrier.oldLayout
       && existing.newLayout == barrier.newLayout
       && existing.srcQueueFamilyIndex == barrier.srcQueueFamilyIndex
       && existing.dstQueueFamilyIndex == barrier.dstQueueFamilyIndex
       && existing.subresourceRange.aspectMask == barrier.subresourceRange.aspectMask
       && existing.subresourceRange.baseMipLevel == barrier.subresourceRange.baseMipLevel
       && existing.subresourceRange.levelCount == barrier.subresourceRange.levelCount
       && existing.subresourceRange.baseArrayLayer == barrier.subresourceRange.baseArrayLayer
       && existing.subresourceRange.layerCount == barrier.subresourceRange.layerCount) {
        existing.srcStageMask |= barrier.srcStageMask;
        existing.srcAccessMask |= barrier.srcAccessMask;
        existing.dstStageMask |= barrier.dstStageMask;
        existing.dstAccessMask |= barrier.dstAccessMask;
        return;
      }
    }

    m_deferredImageBarriers.push_back(barrier);
  }


  void DxvkBarrierBatch::mergeDeferredBarriers() {
    if (m_deferredMemoryBarrier.srcStageMask | m_deferredMemoryBarrier.dstStageMask) {
      m_memoryBarrier.srcStageMask |= m_deferredMemoryBarrier.srcStageMask;
      m_memoryBarrier.srcAccessMask |= m_deferredMemoryBarrier.srcAccessMask;
      m_memoryBarrier.dstStageMask |= m_deferredMemoryBarrier.dstStageMask;
      m_memoryBarrier.dstAccessMask |= m_deferredMemoryBarrier.dstAccessMask;

      m_deferredMemoryBarrier.srcStageMask = 0u;
      m_deferredMemoryBarrier.srcAccessMask = 0u;
      m_deferredMemoryBarrier.dstStageMask = 0u;
      m_deferredMemoryBarrier.dstAccessMask = 0u;
    }

    if (!m_deferredImageBarriers.empty()) {
      for (const auto& deferred : m_deferredImageBarriers) {
        bool merged = false;

        for (auto& existing : m_imageBarriers) {
          if (existing.image == deferred.image
           && existing.oldLayout == deferred.oldLayout
           && existing.newLayout == deferred.newLayout
           && existing.srcQueueFamilyIndex == deferred.srcQueueFamilyIndex
           && existing.dstQueueFamilyIndex == deferred.dstQueueFamilyIndex
           && existing.subresourceRange.aspectMask == deferred.subresourceRange.aspectMask
           && existing.subresourceRange.baseMipLevel == deferred.subresourceRange.baseMipLevel
           && existing.subresourceRange.levelCount == deferred.subresourceRange.levelCount
           && existing.subresourceRange.baseArrayLayer == deferred.subresourceRange.baseArrayLayer
           && existing.subresourceRange.layerCount == deferred.subresourceRange.layerCount) {
            existing.srcStageMask |= deferred.srcStageMask;
            existing.srcAccessMask |= deferred.srcAccessMask;
            existing.dstStageMask |= deferred.dstStageMask;
            existing.dstAccessMask |= deferred.dstAccessMask;
            merged = true;
            break;
          }
        }

        if (!merged)
          m_imageBarriers.push_back(deferred);
      }

      m_deferredImageBarriers.clear();
    }
  }

}
