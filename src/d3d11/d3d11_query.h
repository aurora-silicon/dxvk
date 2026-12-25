#pragma once

#include "../dxvk/dxvk_gpu_event.h"
#include "../dxvk/dxvk_gpu_query.h"

#include "../d3d10/d3d10_query.h"

#include "d3d11_device_child.h"

namespace dxvk {
  
  enum D3D11_VK_QUERY_STATE : uint32_t {
    D3D11_VK_QUERY_INITIAL,
    D3D11_VK_QUERY_BEGUN,
    D3D11_VK_QUERY_ENDED,
  };
  
  class D3D11Query : public D3D11DeviceChild<ID3D11Query1> {
    constexpr static uint32_t MaxGpuQueries = 2;
    constexpr static uint32_t MaxGpuEvents  = 1;
  public:
    
    D3D11Query(
            D3D11Device*        device,
      const D3D11_QUERY_DESC1&  desc);
    
    ~D3D11Query();
    
    HRESULT STDMETHODCALLTYPE QueryInterface(
            REFIID  riid,
            void**  ppvObject) final;
    
    UINT STDMETHODCALLTYPE GetDataSize();
    
    void STDMETHODCALLTYPE GetDesc(D3D11_QUERY_DESC* pDesc) final;

    void STDMETHODCALLTYPE GetDesc1(D3D11_QUERY_DESC1* pDesc) final;

    void Begin(DxvkContext* ctx);
    
    void End(DxvkContext* ctx);
    
    bool STDMETHODCALLTYPE DoBegin();

    bool STDMETHODCALLTYPE DoEnd();

    HRESULT STDMETHODCALLTYPE GetData(
            void*                             pData,
            UINT                              GetDataFlags);
    
    void TrackEndSubmission(uint64_t id) {
      m_endSubmission.store(id, std::memory_order_relaxed);
    }

    bool HasEndSubmission() const {
      return m_endSubmission.load(std::memory_order_relaxed) != 0;
    }

    uint64_t TakeEndSubmission() {
      return m_endSubmission.exchange(0, std::memory_order_relaxed);
    }

    void SetQuerySubmission(uint64_t id) {
      m_querySubmission = id;
      m_pendingPolls = 0u;
    }

    uint64_t GetQuerySubmission() const {
      return m_querySubmission;
    }

    uint32_t IncrementPendingPolls() {
      if (m_pendingPolls != ~0u)
        m_pendingPolls++;
      return m_pendingPolls;
    }

    static constexpr uint32_t DoNotFlushPollThreshold = 4u;
    static constexpr uint32_t TilerPollThreshold      = 2u;

    static bool ShouldFlushOnPending(
            uint64_t  querySubmission,
            uint64_t  currentSubmission,
            uint64_t  completedSubmission,
            uint32_t  pendingPolls,
            bool      doNotFlush,
            bool      trackStalls,
            bool      preferRenderPassOps) {
      // If the query's End was already flushed in a prior submission,
      // flushing new unsubmitted commands cannot help it complete.
      if (querySubmission && querySubmission <= currentSubmission)
        return false;

      // Honor D3D11_ASYNC_GETDATA_DONOTFLUSH for non-spinning polls, while
      // still escalating on repeated polls so apps that spin with DONOTFLUSH
      // cannot deadlock.
      if (doNotFlush && pendingPolls < DoNotFlushPollThreshold)
        return false;

      // On tilers, avoid splitting an in-progress render-pass chain for a
      // one-shot poll on a non-event/non-timestamp query while the GPU
      // already has submitted work in flight; a spinning app flushes on the
      // next poll.
      if (preferRenderPassOps && !trackStalls &&
          currentSubmission > completedSubmission &&
          pendingPolls < TilerPollThreshold)
        return false;

      return true;
    }

    void DoDeferredEnd() {
      TrackEndSubmission(0);
      SetQuerySubmission(0);
      m_state = D3D11_VK_QUERY_ENDED;
      m_resetCtr.fetch_add(1);
    }

    bool IsScoped() const {
      return m_desc.Query != D3D11_QUERY_EVENT
          && m_desc.Query != D3D11_QUERY_TIMESTAMP;
    }

    bool IsEvent() const {
      return m_desc.Query == D3D11_QUERY_EVENT;
    }

    bool TrackStalls() const {
      return m_desc.Query == D3D11_QUERY_EVENT
          || m_desc.Query == D3D11_QUERY_TIMESTAMP
          || m_desc.Query == D3D11_QUERY_TIMESTAMP_DISJOINT;
    }

    bool IsStalling() const {
      return m_stallFlag;
    }

    void NotifyEnd() {
      m_stallMask <<= 1;
    }

    void NotifyStall() {
      m_stallMask |= 1;
      m_stallFlag |= bit::popcnt(m_stallMask) >= 16;
    }
    
    D3D10Query* GetD3D10Iface() {
      return &m_d3d10;
    }

    static HRESULT ValidateDesc(const D3D11_QUERY_DESC1* pDesc);

    static ID3D11Predicate* AsPredicate(ID3D11Query* pQuery) {
      // ID3D11Predicate and ID3D11Query have the same vtable. This
      // saves us some headache in all query-related functions.
      return static_cast<ID3D11Predicate*>(pQuery);
    }
    
    static D3D11Query* FromPredicate(ID3D11Predicate* pPredicate) {
      return static_cast<D3D11Query*>(static_cast<ID3D11Query*>(pPredicate));
    }
    
  private:
    
    D3D11_QUERY_DESC1  m_desc;

    D3D11_VK_QUERY_STATE m_state;
    
    std::array<Rc<DxvkQuery>, MaxGpuQueries> m_query;
    std::array<Rc<DxvkEvent>, MaxGpuEvents>  m_event;

    D3D10Query m_d3d10;

    std::atomic<uint64_t> m_endSubmission = { 0u };
    uint64_t m_querySubmission = 0u;
    uint32_t m_pendingPolls    = 0u;
    uint32_t m_stallMask = 0;
    bool     m_stallFlag = false;

    std::atomic<uint32_t> m_resetCtr = { 0u };

    D3DDestructionNotifier m_destructionNotifier;

    UINT64 GetTimestampQueryFrequency() const;
    
  };
  
}
