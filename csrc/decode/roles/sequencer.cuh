// decode/roles/sequencer.cuh: the sequencer (warp 10) -- posts the work items into the mailbox, claiming CTAs with CLC.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <cutlass/pipeline/pipeline.hpp>
#include <cutlass/arch/barrier.h>
#include <cute/arch/cluster_sm90.hpp>
#include "../../params.h"
#include "../config.cuh"
#include "../../utils.cuh"
#include "contracts/work_item.cuh"
#include "../split.cuh"

namespace scaleshift {

template <Config C> struct Sequencer {   // item 0: the CTA's own; then CLC claims (persistent) or the terminator
    struct Storage {
        alignas(16) uint8_t clc_resp[16];             // the claim's response
        cutlass::arch::ClusterTransactionBarrier clc;  // completes when the response lands
    };
    using R = Rings<C>;
    struct Ports {
        typename R::Item item;
    };
    const DecodeParams& p;
    SharedStorage<C>& sm;
    Ports ports;

    static __device__ void init(SharedStorage<C>& sm) {
        const uint32_t warp = static_cast<uint32_t>(cutlass::canonical_warp_idx_sync());
        if (warp == Roles::kWarpSequencer && cute::elect_one_sync()) sm.sequencer.clc.init(1);
    }

    __device__ Sequencer(const DecodeParams& p_, SharedStorage<C>& sm_)
        : p(p_), sm(sm_), ports{R::item_pipe(sm_, Roles::Role::Sequencer)} {}

    __device__ void run() {
        namespace ptx = cuda::ptx;
        auto item_st = cutlass::make_producer_start_state<typename R::Item>();
        auto post = [&](const WorkItem& w) {
            if (cutlass::canonical_lane_idx() == 0) sm.item = w;
            __threadfence_block();
            ports.item.producer_commit(item_st);
            ++item_st;
        };

        ports.item.producer_acquire(item_st);
        post(WorkItem{(int)blockIdx.y, (int)blockIdx.z, 0u, 0u});

        if constexpr (C.s.split) {
            ports.item.producer_acquire(item_st);
            post(WorkItem{(int)blockIdx.y, -1, 0u, 0u});
            SplitKv<C>::sequencer_poll_max(p, sm);   // gmem: this warp is the reader's fixed-max poller
        } else {
            uint8_t* const resp = sm.sequencer.clc_resp;
            auto* const clc = &sm.sequencer.clc;
            int kvh = (int)blockIdx.y, b = (int)blockIdx.z;
            uint32_t tile0 = 0u, pt_slot0 = 0u;
            cutlass::PipelineState<1> clc_st;   // the response barrier: one stage, walked per claim
            for (;; ++clc_st) {
                ports.item.producer_acquire(item_st);   // a claim only after every reader took the last item
                __syncwarp();
                if (cute::elect_one_sync()) {
                    cutlass::arch::fence_view_async_shared();
                    ptx::clusterlaunchcontrol_try_cancel(resp, reinterpret_cast<uint64_t*>(clc));
                    clc->arrive_and_expect_tx(sizeof(sm.sequencer.clc_resp));
                }
                const uint32_t n_tiles = (uint32_t)tiles_of(p.seq_lens[b]);
                tile0 += n_tiles;
                pt_slot0 += ceil_div(n_tiles, C.s.tiles_per_pt_slot);
                clc->wait(clc_st.phase());
                const uint4 r = *reinterpret_cast<const uint4*>(resp);
                if (ptx::clusterlaunchcontrol_query_cancel_is_canceled(r)) {
                    kvh = (int)ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_y<uint32_t>(r);
                    b = (int)ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_z<uint32_t>(r);
                } else {
                    b = -1;
                }
                post(WorkItem{kvh, b, tile0, pt_slot0});
                if (b < 0) break;
            }
        }
    }
};

}  // namespace scaleshift
