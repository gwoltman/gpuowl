// Copyright (C) Mihai Preda
#if WAVEFRONT_R2

// Wave64 GPUs (gfx9): unroll the GF31 twiddle loops of fft_WIDTH too (see tabMul).  On gfx906 that is 3-4 % fewer VALU cycles in the
// FFT3161 / FFT323161 carryFused, at the same or better occupancy.  RDNA keeps them rolled: there the unrolled carryFused was slower.
#if defined(WAVEFRONT) && WAVEFRONT == 64
#define TABMUL_UNROLL31 1
#endif

#include "base.cl"
#include "fftwidth.cl"

// Keep the table in its original units and rescale only on the
// fast carry path. The absolute weight is about 2^48 / NWORDS.
// Divide by 2^32 or 2^61 before the FMA to remove its scaled addend.
#if (FASTFP&1) && HYBRID_WEIGHT_TABLE && !CARRY96 && CARRY64 && !MUL3 && !LL && EXP/NWORDS>=33 && EXP/NWORDS<60
 #if FFT_TYPE==FFT3261 && CARRY_FAST2
  #define FASTFP_SCALE 32
 #elif FFT_TYPE==FFT323161 && H7_CARRY && CRT_HYBRID_ORDER==1
  #define FASTFP_SCALE 61
 #endif
#endif
#else

#include "base.cl"
#include "fftwidth.cl"
#endif
#include "carryutil.cl"
#include "weight.cl"

#define INCLUDE_FILE "middle.cl"
#include "expand.cl"
#if WAVEFRONT_R2

#if CARRY_SPLIT > 1
// carryFused launched in CARRY_SPLIT parts (see Gpu::carryFused): the workgroups of a part are numbered from its global offset
#define get_group_id(d) (get_group_id(d) + (u32) get_global_offset(d) / (G_W * WMUL))
#endif
#endif

// Accept a priority scale of 0 to 3
void setPriority(int p) {
#if defined(__has_builtin) && __has_builtin(__builtin_amdgcn_s_setprio)
  if (p == 0) __builtin_amdgcn_s_setprio(0);
  if (p == 1) __builtin_amdgcn_s_setprio(1);
  if (p == 2) __builtin_amdgcn_s_setprio(2);
  if (p == 3) __builtin_amdgcn_s_setprio(3);
#endif
}

void spin() {
#if defined(__has_builtin) && __has_builtin(__builtin_amdgcn_s_sleep)
  __builtin_amdgcn_s_sleep(0);
#else
  // nothing: just spin
  // on Nvidia: see if there's some brief sleep function
#endif
}

// CS_FENCE=1 makes carryFused's hand-offs between workgroups (the carry shuttle and the in-place lines-read flag) use device-scope
// release/acquire fences, as the OpenCL 2.0 memory model requires: the data is written and read with plain loads and stores, and
// write_mem_fence/read_mem_fence and barrier(CLK_LOCAL_MEM_FENCE) only order memory within a workgroup.  AMD and nVidia have run
// without them for years, so they stay off there.  Elsewhere (Intel, whose L1 caches are not coherent with each other) they are on.
// On an Intel Arc A770 the fences alone were not enough (see CS_ATOMIC below); they stay on there to order CS_ATOMIC's relaxed atomics.
#if !defined(CS_FENCE)
#if WAVEFRONT_R2
#if defined(CS_RING) && CS_RING
// CS_RING (see below) reuses shuttle slots within one launch, so a reader's L0/L1 cache can hold a slot's line from the previous
// round: the device-scope acquire is what drops it (on AMD buffer_gl0_inv/buffer_wbinvl1).
#define CS_FENCE 1
#else
#define CS_FENCE (!AMDGPU && !NVIDIAGPU)
#endif
#else
#define CS_FENCE (!AMDGPU && !NVIDIAGPU)
#endif
#endif

// The two sides of a hand-off between workgroups (see CS_FENCE above).  Every work-item that wrote shared data calls
// csReleaseFence() before the barrier that precedes the ready-flag store, and every work-item that reads it calls csAcquireFence()
// after the barrier that follows the flag wait: the acquire is what makes an Intel GPU drop stale L1 lines of the carry shuttle,
// which every iteration rewrites in place.
//
// On sm_120 the fences are PTX's one-sided ones:  fence.release.gpu before the flag store and fence.acquire.gpu after the flag wait,
// in place of write_mem_fence/read_mem_fence, which both CUDA and nVidia's OpenCL compile to membar.gl (fence.sc.gpu) on both sides.
// The ready flags are strong (volatile) accesses, so the flag-writing and flag-reading lanes form PTX's message-passing pattern; the
// other lanes rely on the barriers, as before.  The producer's fence then has no L1 invalidate and the consumer's no MEMBAR.SC.GPU.
// RTX 5080: carryFused 2-5% faster (4:256:11:512 -2.0% per iteration, 1:512:8:512 -1.0%).  fence.acq_rel.gpu on both sides gained
// nothing on the 5080 or a TITAN V.  One-sided fences need sm_90+ and PTX ISA 8.6 (CUDA 12.8).  Every driver and NVRTC that can target
// sm_120 provides that.  For sm_90/sm_100 (Hopper, datacenter Blackwell; untimed) only the CUDA build can check its NVRTC version:  an
// older driver's OpenCL compiler may emit an older PTX ISA.
#if WAVEFRONT_R2
#if HAS_PTX >= 1200 || (CUDA_BACKEND && HAS_PTX >= 900 && defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
#define CS_RELEASE_FENCE() __asm volatile("fence.release.gpu;" : : : "memory")
#define CS_ACQUIRE_FENCE() __asm volatile("fence.acquire.gpu;" : : : "memory")
#else
#define CS_RELEASE_FENCE() write_mem_fence(CLK_GLOBAL_MEM_FENCE)
#define CS_ACQUIRE_FENCE() read_mem_fence(CLK_GLOBAL_MEM_FENCE)
#endif
#else
#if HAS_PTX >= 1200 || (CUDA_BACKEND && HAS_PTX >= 900 && defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
#define CS_RELEASE_FENCE() __asm volatile("fence.release.gpu;" : : : "memory")
#define CS_ACQUIRE_FENCE() __asm volatile("fence.acquire.gpu;" : : : "memory")
#elif METAL_BACKEND && CS_FENCE
// On Metal, atomic_work_item_fence already emits a device-scope seq_cst fence; avoid emitting a second one via write/read_mem_fence.
#define CS_RELEASE_FENCE()
#define CS_ACQUIRE_FENCE()
#else
#define CS_RELEASE_FENCE() write_mem_fence(CLK_GLOBAL_MEM_FENCE)
#define CS_ACQUIRE_FENCE() read_mem_fence(CLK_GLOBAL_MEM_FENCE)
#endif
#endif
void csReleaseFence(void) {
  CS_RELEASE_FENCE();
#if CS_FENCE
  atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_device);
#endif
}
void csAcquireFence(void) {
  CS_ACQUIRE_FENCE();
#if CS_FENCE
  atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_device);
#endif
}

// CS_ATOMIC=1: every carry shuttle store and load is a relaxed device-scope atomic on each 32-bit piece of the carry.  Atomics go to
// the device's coherent cache level (on Intel the L3, not the per-core L1), so a stale cached copy cannot be read whatever the fences
// do.  The pieces need no ordering among themselves: the hand-off's ready flag and fences order the whole carry.
// On an Intel Arc A770 (driver 32.0.101.9034) carryFused gave EEs about once per 100000 iterations with CS_FENCE=1 alone (M31+M61
// 1:512:8:512:202 failed 3 runs of 3), and on every attempt with WMUL=1 (FP32+M61), while the same runs passed on a TITAN V and a
// Radeon VII.  With CS_ATOMIC=1 they passed, at about 1% cost.  So it is on except on AMD and nVidia, which compile as before.
#if !defined(CS_ATOMIC)
#define CS_ATOMIC (!AMDGPU && !NVIDIAGPU)
#endif
#if CS_ATOMIC
#define CS_AT(p) ((global atomic_uint *) (p))
void OVERLOAD csAtomicStore(P(i32) p, i32 v) { atomic_store_explicit(CS_AT(p), (uint) v, memory_order_relaxed, memory_scope_device); }
void OVERLOAD csAtomicStore(P(i64) p, i64 v) { csAtomicStore((P(i32)) p, (i32) v); csAtomicStore((P(i32)) p + 1, (i32) (v >> 32)); }
void OVERLOAD csAtomicStore(P(i96) p, i96 v) {
  csAtomicStore((P(i32)) p, v.hi32); csAtomicStore((P(i32)) p + 1, (i32) v.mid32); csAtomicStore((P(i32)) p + 2, (i32) v.lo32);
}
i32 OVERLOAD csAtomicLoad(P(i32) p) { return (i32) atomic_load_explicit(CS_AT(p), memory_order_relaxed, memory_scope_device); }
i64 OVERLOAD csAtomicLoad(P(i64) p) { u32 lo = (u32) csAtomicLoad((P(i32)) p); i32 hi = csAtomicLoad((P(i32)) p + 1); return ((i64) hi << 32) | lo; }
i96 OVERLOAD csAtomicLoad(P(i96) p) {
  i96 v; v.hi32 = csAtomicLoad((P(i32)) p); v.mid32 = (u32) csAtomicLoad((P(i32)) p + 1); v.lo32 = (u32) csAtomicLoad((P(i32)) p + 2); return v;
}
#undef CSSTORE
#undef CSLOAD
#define CSSTORE(mem, val) csAtomicStore((mem), (val))
#define CSLOAD(mem)       csAtomicLoad(mem)
#endif

// WMUL (lines per workgroup) defaults to 2, see base.cl
#if WAVEFRONT_R2
#ifndef WMUL
#define WMUL 2
#endif

// Carry shuffling within a workgroup does not rotate columns at PFA boundaries.
// The host normalizes WMUL; reject inconsistent direct kernel configurations too.
#if PFA && (PFA_BH % WMUL)
#error WMUL must divide PFA_BH so every rotated carry starts a workgroup
#endif
#endif

// AMD (GCN) pays per load instruction: each lane's carries go 16 bytes at a time (global_load_dwordx4), with neighboring lanes adjacent.
// CS_GROUP is the carries in 16 bytes, taken from the carry[] array at the call site (all of them use it): 4 for 32-bit carries, 2 for
// 64-bit, 1 (no grouping) for FFT323161's 96-bit carries, which are kept in two planes.  On a Radeon VII this was 11% faster than unit
// stride for 32-bit carries (512:16:512) and 1-2% for 64-bit (types 1, 2), and up to 2% faster than each lane's NW carries in a row.
// nVidia coalesces per instruction and is fastest with unit stride (3-6% on a TITAN V; 16-byte groups were 0.3-1.5% slower).
#if AMDGPU
#define CS_GROUP                        (16 / (u32) sizeof(carry[0]))
#define CarryShuttleAccess(me,i)        ((me) * CS_GROUP + (i) % CS_GROUP + (i) / CS_GROUP * CS_GROUP * G_W)
#else
#define CarryShuttleAccess(me,i)        ((me) + (i) * G_W)
#endif

// Carry shuttle stores and loads.  A 96-bit carry is kept in two planes, its low 64 bits and then its high 32 bits, so each part is a
// plain i64 or i32 access.  The second plane starts after the first's NWORDS / 2 + WIDTH i64s (see bufCarry in Gpu.cpp).
#define CS_PLANE2       (NWORDS / 2 + WIDTH)
void OVERLOAD csStore(P(i64) cs, u32 pos, i32 c) { CSSTORE(&((P(i32)) cs)[pos], c); }
void OVERLOAD csStore(P(i64) cs, u32 pos, i64 c) { CSSTORE(&cs[pos], c); }
void OVERLOAD csStore(P(i64) cs, u32 pos, i96 c) { CSSTORE(&cs[pos], (i64) i96_lo64(c)); CSSTORE(&((P(i32)) (cs + CS_PLANE2))[pos], (i32) i96_hi32(c)); }
void OVERLOAD csLoad(P(i64) cs, u32 pos, i32 *c) { *c = CSLOAD(&((P(i32)) cs)[pos]); }
void OVERLOAD csLoad(P(i64) cs, u32 pos, i64 *c) { *c = CSLOAD(&cs[pos]); }
void OVERLOAD csLoad(P(i64) cs, u32 pos, i96 *c) {
  i64 lo = CSLOAD(&cs[pos]);
  i32 hi = CSLOAD(&((P(i32)) (cs + CS_PLANE2))[pos]);
  *c = make_i96(hi, (u64) lo);
}

// carryFused signals "carries ready" once per READY_LANES lanes of a G_W-wide line: once per wavefront, or once per line when a line is
// narrower than a wavefront (G_W = 32, radix 8 at WIDTH 256, on a 64-lane AMD wavefront).  READY_PER_LINE flags per line.
#define READY_LANES     (G_W < WAVEFRONT ? G_W : WAVEFRONT)
#define READY_PER_LINE  (G_W / READY_LANES)

// In place, the last workgroup (gr == H / WMUL) redoes group 0's lines and overwrites them.  Carries only pass from one group to the
// next, so nothing orders that write after group 0's read of the same lines: the last group waits on group H / WMUL - 1 only, and every
// group publishes its carries before waiting for its own.  If group 0 starts late it reads lines that are already overwritten and hands
// bad carries to group 1.  On nVidia this happens when the GPU is time-sliced with another process while CUDA graphs are in use.
// So group 0 raises a flag once it has read its lines, and the last group waits for that flag (and clears it) before writing.  The flag
// uses the first ready[] slot past those of the carry hand-off.
#define LINES_READ_FLAG (BIG_HEIGHT / WMUL * READY_PER_LINE)
#if WAVEFRONT_R2

// CS_RING=R (a power of 2, default 0 = off): the carry shuttle and its ready flags are a ring of R groups' slots, group gr using slot
// gr % R, instead of one slot per group.  Every group writes fresh shuttle addresses otherwise, 8-17 MB per iteration, and each line is
// written back to DRAM when the data stream evicts it from a small L2 (4 MB on a Radeon VII or TITAN V); a ring small enough to stay
// in L2 avoids that.  A slot is reused only after its reader is done with it: the ready flag of a slot counts its uses, 2k+1 = round
// k's carries are in, 2k+2 = round k's carries have been read (0 after the last round, so the flags are all 0 again for the next launch).
#if !defined(CS_RING)
#define CS_RING 0
#endif
#if CS_RING == 1 || (CS_RING & (CS_RING - 1))
#error CS_RING must be a power of 2, at least 2 (with 1 a group would wait for its own read)
#endif
#if CS_RING && CS_RING < BIG_HEIGHT / WMUL
#define CS_SLOT(g)          ((g) % CS_RING)
#define CS_FULL(g)          (2 * ((g) / CS_RING) + 1)
#define CS_FREED(g)         ((g) + CS_RING < BIG_HEIGHT / WMUL ? 2 * ((g) / CS_RING) + 2 : 0)
#define CS_NOT_FULL(v, g)   ((v) != CS_FULL(g))
#else
#undef CS_RING
#define CS_RING 0
#define CS_SLOT(g)          (g)
#define CS_FULL(g)          1
#define CS_NOT_FULL(v, g)   (!(v))
#endif

// CS_RING: before group gr writes its carries, wait until the reader of the slot's previous round (group gr - CS_RING + 1) is done.
void csWaitSlotFree(P(u32) ready, u32 gr, u32 lowMe) {
#if CS_RING
#if OLD_FENCE
  u32 pos = CS_SLOT(gr);
#else
  u32 pos = CS_SLOT(gr) * READY_PER_LINE + lowMe / READY_LANES;
#endif
  if (lowMe % READY_LANES == 0) {
    while (atomic_load_explicit((global atomic_uint *) &ready[pos], memory_order_relaxed, memory_scope_device) != 2 * (gr / CS_RING)) { spin(); }
  }
  sync();
  csAcquireFence();
#endif
}

// CS_RING: group gr has loaded the carries of group gr - 1; free their slot.  With rotated carries a lane reads another lane's carries,
// possibly another wavefront's, so the whole workgroup must be done.  Every work-item of the workgroup calls this.
void csFreeSlot(P(u32) ready, u32 gr, u32 me, bool rotated) {
#if CS_RING
  u32 g = gr - 1;
#if OLD_FENCE
  rotated = true;                     // One flag per group
#endif
  if (rotated) {
    barrier(CLK_GLOBAL_MEM_FENCE);    // every work-item's carry loads are done
#if OLD_FENCE
    if (me == 0) { atomic_store_explicit((global atomic_uint *) &ready[CS_SLOT(g)], CS_FREED(g), memory_order_release, memory_scope_device); }
#else
    if (me < G_W && me % READY_LANES == 0) {
      atomic_store_explicit((global atomic_uint *) &ready[CS_SLOT(g) * READY_PER_LINE + me / READY_LANES], CS_FREED(g), memory_order_release, memory_scope_device);
    }
#endif
  } else if (me < G_W) {
    csReleaseFence();
    sync();                           // every lane of the wavefront has loaded its carries
    if (me % READY_LANES == 0) {
      atomic_store_explicit((global atomic_uint *) &ready[CS_SLOT(g) * READY_PER_LINE + me / READY_LANES], CS_FREED(g), memory_order_release, memory_scope_device);
    }
  }
#endif
}
#endif

void signalLinesRead(P(u32) ready) {
  if (!INPLACE) return;
  csReleaseFence();   // group 0's reads of the lines are ordered before the flag (on Intel: complete before it is raised)
  bar();     // every work-item of group 0 is done reading
  if (get_local_id(0) == 0) { atomic_store((global atomic_uint *) &ready[LINES_READ_FLAG], 1); }
}

void waitLinesRead(P(u32) ready) {
  if (!INPLACE) return;
  if (get_local_id(0) == 0) {
    do { spin(); } while(!atomic_load_explicit((global atomic_uint *) &ready[LINES_READ_FLAG], memory_order_relaxed, memory_scope_device));
    ready[LINES_READ_FLAG] = 0;
  }
  bar();
  csAcquireFence();   // the last group's writes of the lines come after group 0's reads
}

// The last WMUL workgroup's carries have been written to global memory.  Now we shuffle WMUL-1 workgroups carries up using local memory.
void OVERLOAD shufl_carries_up(local void *lds2, i64 *carry, u32 me, u32 lowMe) {
  // If WMUL is one, there is no shuffling of carries
  // AMD's OpenCL Windows compiler generates warnings about always true if statements for WMUL-1.  So instead of the clean looking if statement below we use the uglier #if
  //if (WMUL == 1) return;
#if WMUL > 1

  const u32 lds_i64s = LDS_SHUFL_BYTES(WMUL) / sizeof(i64);         // Number of i64s in LDS used by shufl for each WMUL workgroup
  local i64 *lds = (local i64 *) lds2;

  // Handle nasty case where we are writing 8-byte quantities but SHUFL_BYTES_W is only 4 bytes
  if (SHUFL_BYTES_W == 4) {
    if (WMUL == 2) {
      // Full barrier needed as we are using the entire LDS buffer.
      bar();
      // Write the carries.  This will use the entire LDS buffer.
      if (me < G_W) for (i32 i = 0; i < NW; ++i) lds[i * G_W + lowMe] = carry[i];
      // Read carries from previous WMUL workgroup
      bar();
      if (me >= G_W) for (i32 i = 0; i < NW; ++i) carry[i] = lds[i * G_W + lowMe];
      // Full barrier needed as one workgroup just read data from two workgroups LDS buffer.  Not compatible with shufl().
      bar();
    }

    // The really nasty case where all the carries will not fit in LDS memory
    else {
      lds += (me / G_W) * lds_i64s + lowMe;                         // This WMUL workgroup's LDS area
      // Write half the carries to next WMUL's workgroup LDS area
      bar();
      if (me < (WMUL-1) * G_W) for (i32 i = 0; i < NW/2; ++i) lds[lds_i64s + i * G_W] = carry[i];
      // Read carries from our WMUL workgroup LDS area
      bar();
      if (me >= G_W) for (i32 i = 0; i < NW/2; ++i) carry[i] = lds[i * G_W];
      // Write the other half of the carries
      bar();
      if (me < (WMUL-1) * G_W) for (i32 i = 0; i < NW/2; ++i) lds[lds_i64s + i * G_W] = carry[i + NW/2];
      // Read carries from our WMUL workgroup LDS area.  Compatible with shufl when no trailing bar() needed.
      bar();
      if (me >= G_W) for (i32 i = 0; i < NW/2; ++i) carry[i + NW/2] = lds[i * G_W];
      // One last bar() is needed when sharing LDS memory.  This is because when sharing a workgroup will write to more than its own LDS area.
      if (SHARING_LDS(WMUL)) bar();
    }
  }

  // Easy case.  Write carries to local memory (except last WMUL workgroup which was written to global memory).
  else {
    lds += (me / G_W) * lds_i64s + lowMe;                         // This WMUL workgroup's LDS area
    // Full barrier needed as we are moving data to next WMUL workgroup's LDS area
    bar();
    if (me < (WMUL-1) * G_W) for (i32 i = 0; i < NW; ++i) lds[lds_i64s + i * G_W] = carry[i];
    // Full barrier needed as we just moved data from one WMUL workgroup LDS area to the another WMUL workgroup's LDS area
    bar();
    // Read carries from our WMUL workgroup's LDS area.  This is compatible with shufl when no trailing bar() is required.
    if (me >= G_W) for (i32 i = 0; i < NW; ++i) carry[i] = lds[i * G_W];
    // One last bar() is needed when sharing LDS memory.  This is because when sharing a workgroup will write to more than its own LDS area.
    if (SHARING_LDS(WMUL)) bar();
  }

#endif
}

// The last WMUL workgroup's carries have been written to global memory.  Now we shuffle WMUL-1 workgroup carries up using local memory.
void OVERLOAD shufl_carries_up(local void *lds2, i32 *carry, u32 me, u32 lowMe) {
  // If WMUL is one, there is no shuffling of carries
  // AMD's OpenCL Windows compiler generates warnings about always true if statements for WMUL-1.  So instead of the clean looking if statement below we use the uglier #if
  //if (WMUL == 1) return;
#if WMUL > 1

  const u32 lds_i32s = LDS_SHUFL_BYTES(WMUL) / sizeof(i32);     // Number of i32s in LDS used by shufl for each WMUL workgroup
  local i32 *lds = (local i32 *) lds2;
  lds += (me / G_W) * lds_i32s + lowMe;                         // This WMUL workgroup's LDS area

  // Write carries to local memory (except last WMUL workgroup which was written to global memory)
  // Full barrier needed as we are moving data to next WMUL workgroup's LDS area
  bar();
  if (me < (WMUL-1) * G_W) for (i32 i = 0; i < NW; ++i) lds[lds_i32s + i * G_W] = carry[i];
  // Full barrier needed as we just moved data from one WMUL workgroup LDS area to the another WMUL workgroup's LDS area
  bar();
  // Read carries from our WMUL workgroup's LDS area.  This is compatible with shufl when no trailing bar() is required.
  if (me >= G_W) for (i32 i = 0; i < NW; ++i) carry[i] = lds[i * G_W];
  // One last bar() is needed when sharing LDS memory.  This is because when sharing a workgroup will write to more than its own LDS area.
  if (SHARING_LDS(WMUL)) bar();

#endif
}

// A 96-bit carry is shuffled as its low 64 bits and then its high 32 bits
void OVERLOAD shufl_carries_up(local void *lds2, i96 *carry, u32 me, u32 lowMe) {
#if WMUL > 1
  i64 lo[NW];
  i32 hi[NW];
  for (i32 i = 0; i < NW; ++i) { lo[i] = i96_lo64(carry[i]); hi[i] = i96_hi32(carry[i]); }
  shufl_carries_up(lds2, lo, me, lowMe);
  shufl_carries_up(lds2, hi, me, lowMe);
  for (i32 i = 0; i < NW; ++i) { carry[i] = make_i96(hi[i], (u64) lo[i]); }
#endif
}


#if FFT_TYPE == FFT64

// The "carryFused" is equivalent to the sequence: fftW, carryA, carryB, fftPremul.
// It uses "stairway forwarding" (forwarding carry data from one workgroup to the next)
KERNEL_CAP(G_W * WMUL) carryFused(PA_CF(T2) out, CPA_CF(T2) in, P(i64) carryShuttle, P(u32) ready, Trig smallTrig,
                              ConstBigTab CONST_THREAD_WEIGHTS, BigTab THREAD_WEIGHTS, P(uint) bufROE) {
  local T2 lds[LDS_BYTES(WMUL) / sizeof(T2)];
  LDSinit(lds, WMUL);

  T2 u[NW];

  u32 gr = get_group_id(0);
  u32 me = get_local_id(0);

  u32 H = BIG_HEIGHT;
#if WMUL == 1
  u32 lowMe = me;
  u32 line = gr;
#else
  u32 lowMe = me % G_W;           // lane-id in one of the WMUL sub-workgroups.
  u32 line = gr * WMUL + me / G_W;
#endif
  if (line >= H) line -= H;

  setPriority(3);

  dependentLaunchWait();   // Previous kernel was fftMiddleOutFP64

  readCarryFusedLines(in, u, gr, me, line, lowMe);

// Try this weird FFT_width call that adds a "hidden zero" when unrolling.  This prevents the compiler from finding
// common sub-expressions to re-use in the second fft_WIDTH call.  Re-using this data requires dozens of VGPRs
// which causes a terrible reduction in occupancy.
  u32 zerohack = ZEROHACK_W * (u32) get_group_id(0) / 131072;
  fft_WIDTH1(lds + zerohack, u, smallTrig + zerohack, WMUL, lowMe);

  Word2 wu[NW];
#if !NVIDIAGPU || CUDA_BACKEND
  T2 weights = fancyMul(TFLOAD(&THREAD_WEIGHTS[lowMe]), TSLOAD(&THREAD_WEIGHTS[G_W + line]));
#else
  T2 weights = fancyMul(TFLOAD(&THREAD_WEIGHTS[lowMe]), CONST_THREAD_WEIGHTS[line % 64]);
  weights.x = optionalDouble(weights.x);
  weights.y = optionalHalve(weights.y);
  weights = fancyMul(weights, CONST_THREAD_WEIGHTS[64 + line / 64]);
#endif

  P(CFcarry) carryShuttlePtr = (P(CFcarry)) carryShuttle;
  CFcarry carry[NW+1];

  float roundMax = 0;
  float carryMax = 0;

  // Calculate the most significant 32-bits of FRAC_BPW * the word index.  Also add FRAC_BPW_HI to test first biglit flag.
  u32 word_index = (lowMe * H + line) * 2;
  u32 frac_bits = fracBits(word_index) + FRAC_BPW_HI;
  const u32 frac_bits_bigstep = fracBits(G_W * H * 2);
  u32 starting_frac_bits = frac_bits;

  // Apply the inverse weights and carry propagate pairs to generate the output carries

#if PFA
  // Pair 0's weights from the PFA tables, the other pairs' by a compile-time step from it, see pfaFWeightStep and pfaFracBitsStep32
  u32 const pfaR0 = pfaRow0(lowMe, line);
  u32 const pfaF0 = pfaFrac32(lowMe, line, pfaR0), pfaF0Wrap = pfaFrac32Wrap(pfaF0);
  T2 pfaW0, pfaW1;
  pfaWeightsI(lowMe, 0, line, THREAD_WEIGHTS, &pfaW0, &pfaW1);
  T invBase = pfaW0.x;
#else
  T invBase = optionalDouble(weights.x);
#endif
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (u32 i = 0; i < NW; ++i) {
#if PFA
    T invWeight1 = i == 0 ? invBase : optionalDouble(fancyMul(invBase, pfaIWeightStep(i)));
    frac_bits = pfaFracBitsStep32(pfaF0, pfaF0Wrap, pfaR0, i);
#else
    T invWeight1 = i == 0 ? invBase : optionalDouble(fancyMul(invBase, iweightStep(i)));
#endif
    T invWeight2 = optionalDouble(fancyMul(invWeight1, IWEIGHT_STEP));

    // Generate big-word/little-word flags
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
    bool biglit1 = frac_bits >= -FRAC_BPW_HI;   // Same as frac_bits + FRAC_BPW_HI <= FRAC_BPW_HI;

    // Apply the inverse weights, optionally compute roundoff error, and convert to integer.  Also apply MUL3 here.
    // Then propagate carries through two words (the first carry does not have to be accurately calculated because it will
    // be accurately calculated by carryFinal later on).  The second carry must be accurate for output to the carry shuttle.
    wu[i] = weightAndCarryPairSloppy(SWAP_XY(u[i]), U2(invWeight1, invWeight2),
                      // For an LL test, add -2 as the very initial "carry in"
                      // We'd normally use logical &&, but the compiler whines with warning and bitwise fixes it
                      (LL & (i == 0) & (line==0) & (me == 0)) ? -2 : 0, biglit0, biglit1, &carry[i], &roundMax, &carryMax);

    // Generate frac_bits for next pair
    frac_bits += frac_bits_bigstep;
  }
  frac_bits = starting_frac_bits;     // Restore starting frac_bits for applying weights after carry propagation

  // Write out our carries for the last line in this group. Only groups 0 to H/WMUL-1 need to write carries out.
  // Group H/WMUL is a duplicate of group 0 (producing the same results) so we don't care about that group writing out,
  // but it's fine either way.
  // AMD's OpenCL Windows compiler generates warnings about always true if statements for WMUL-1.  So instead an #if is required
#if WMUL == 1
  if (gr < H) {
#else
  if (gr < H / WMUL && me >= (WMUL-1) * G_W) {
#endif
    for (i32 i = 0; i < NW; ++i) { CSSTORE(&carryShuttlePtr[gr * WIDTH + CarryShuttleAccess(lowMe, i)], carry[i]); }

    // Tell next group that its carries are ready
    csReleaseFence();
#if !OLD_FENCE
    sync();   // Make sure all lanes have completed the CSSTORE
    if (lowMe % READY_LANES == 0) {
      u32 pos = gr * READY_PER_LINE + lowMe / READY_LANES;
      atomic_store((global atomic_uint *) &ready[pos], 1);
    }
#endif
  }

#if OLD_FENCE
  // Order the carry stores ahead of the ready flag.  This barrier must be reached by every work-item of the
  // workgroup: gr is uniform, but "me >= (WMUL-1) * G_W" is not, and a barrier under divergent control flow
  // is undefined.  No barrier is needed when a sub-workgroup is a single wavefront.
  if (gr < H / WMUL) {
    bar(G_W);
#if WMUL == 1
    if (lowMe == 0) { atomic_store((global atomic_uint *) &ready[gr], 1); }
#else
    if (me >= (WMUL-1) * G_W && lowMe == 0) { atomic_store((global atomic_uint *) &ready[gr], 1); }
#endif
  }
#endif

  // Group zero will be redone when gr == H / WMUL
  if (gr == 0) { signalLinesRead(ready); return; }

  // The redo of line 0 takes its carries from column x - 1 of the last line.  With PFA so do the other lines that are multiples of PFA_BH.
#if PFA
  bool rotatedCarries = pfaRotatedLine(gr * WMUL);
#else
  bool rotatedCarries = gr >= H / WMUL;
#endif

  // Do some work while our carries may not be ready
  setPriority(0);

#if ROE
  updateStats((local u32 *) lds, G_W * WMUL, H / WMUL, bufROE, roundMax);
#elif STATS & (1 << MUL3)
  updateStats((local u32 *) lds, G_W * WMUL, H / WMUL, bufROE, carryMax);
#endif

  // Calculate inverse weights
#if PFA
  T base = pfaW0.y;
#else
  T base = optionalHalve(weights.y);
#endif
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (u32 i = 0; i < NW; ++i) {
#if PFA
    T weight1 = i == 0 ? base : optionalHalve(fancyMul(base, pfaFWeightStep(i)));
#else
    T weight1 = i == 0 ? base : optionalHalve(fancyMul(base, fweightStep(i)));
#endif
    T weight2 = optionalHalve(fancyMul(weight1, WEIGHT_STEP));
    u[i] = U2(weight1, weight2);
  }

  // Shuffle carries up
  shufl_carries_up(lds, carry, me, lowMe);

  // Wait until our carries are ready.  The barrier below must be reached by every work-item of the
  // workgroup, so the spin-wait and the barrier sit outside the "me < G_W" guard.
#if OLD_FENCE
  if (me == 0) { do { spin(); } while(!atomic_load_explicit((global atomic_uint *) &ready[gr - 1], memory_order_relaxed, memory_scope_device)); }
  bar();
#endif
  if (me < G_W) {
#if OLD_FENCE
    csAcquireFence();
    // Clear carry ready flag for next iteration
    if (me == 0) ready[gr - 1] = 0;
#else
    u32 pos = (gr - 1) * READY_PER_LINE + me / READY_LANES;
    if (me % READY_LANES == 0) {
      do { spin(); } while(atomic_load_explicit((global atomic_uint *) &ready[pos], memory_order_relaxed, memory_scope_device) == 0);
    }
    sync();
    csAcquireFence();
    // Clear carry ready flag for next iteration
    if (me % READY_LANES == 0) ready[(gr - 1) * READY_PER_LINE + me / READY_LANES] = 0;
#endif
    setPriority(1);
  }

#if !OLD_FENCE
  // For the last group the carry reading is shifted, so the per-wavefront ready flags are not enough and a
  // barrier is needed.  gr is uniform but "me < G_W" is not, so the barrier is taken outside that guard and
  // the shuttle reads resume in a second "me < G_W" block.
  if (rotatedCarries) { bar(); }
#endif

  if (me < G_W) {

    // Read from the carryShuttle carries produced by the previous WIDTH group.  Rotate carries from the last WIDTH line.
    // The new carry layout lets the AMD compiler generate global_load_dwordx4 instructions.
    if (!rotatedCarries) {
      #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
      for (i32 i = 0; i < NW; ++i) {
        carry[i] = CSLOAD(&carryShuttlePtr[(gr - 1) * WIDTH + CarryShuttleAccess(me, i)]);
      }
    } else {

      #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
      for (i32 i = 0; i < NW; ++i) {
        carry[i] = CSLOAD(&carryShuttlePtr[(gr - 1) * WIDTH + CarryShuttleAccess((me + G_W - 1) % G_W, i) /* ((me!=0) + NW - 1 + i) % NW*/]);
      }

      if (me == 0) {
        carry[NW] = carry[NW-1];
        for (i32 i = NW-1; i; --i) { carry[i] = carry[i-1]; }
        carry[0] = carry[NW];
      }
    }
  }

  // Apply each 32 or 64 bit carry to the 2 words.  Then apply the weights -- or if FUSE_WEIGHT_BUTTERFLY apply weights only for the "low" i indices.
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (i32 i = 0; i < NW; ++i) {
#if PFA
    frac_bits = pfaFracBitsStep32(pfaF0, pfaF0Wrap, pfaR0, i);
#endif
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
    wu[i] = carryFinal(wu[i], carry[i], biglit0);
    if (!FUSE_WEIGHT_BUTTERFLY || i < NW/2) u[i] = U2(u[i].x * wu[i].x, u[i].y * wu[i].y);
    // Generate frac_bits for next pair
    frac_bits += frac_bits_bigstep;
  }

  // To save a few F64 ops we do the first butterfly of the radix-4 or radix-8 step here using FMA to apply half of the weights.
  if (FUSE_WEIGHT_BUTTERFLY) {
    for (i32 i = 0; i < NW/2; ++i) {
      T2 weights = u[i + NW/2];                                     // The weights are still in the high half of u
      u[i + NW/2] = U2((T) wu[i + NW/2].x, (T) wu[i + NW/2].y);     // The FFT values to apply the weights to are in wu.
      X2ad(u[i], u[i + NW/2], weights);                             // Compute u[i] +/- weights * u[i+NW/2]
    }
   }

  dependentLaunch();   // Next kernel will be fftMiddleInFP64

  // fft_WIDTH2 itself knows (via its callnum) to skip the first radix butterfly when FUSE_WEIGHT_BUTTERFLY is set.
  fft_WIDTH2(lds, u, smallTrig, WMUL, lowMe);
  if (gr == H / WMUL) { waitLinesRead(ready); }
  writeCarryFusedLines(u, out, gr, me, line, lowMe);
}


/**************************************************************************/
/*            Similar to above, but for an FFT based on FP32              */
/**************************************************************************/

#elif FFT_TYPE == FFT32

// The "carryFused" is equivalent to the sequence: fftW, carryA, carryB, fftPremul.
// It uses "stairway forwarding" (forwarding carry data from one workgroup to the next)
KERNEL_CAP(G_W * WMUL) carryFused(PA_CF(F2) out, CPA_CF(F2) in, P(i64) carryShuttle, P(u32) ready, TrigFP32 smallTrig,
                              ConstBigTabFP32 CONST_THREAD_WEIGHTS, BigTabFP32 THREAD_WEIGHTS, P(uint) bufROE) {
  local F2 lds[LDS_BYTES(WMUL) / sizeof(F2)];
  LDSinit(lds, WMUL);

  F2 u[NW];

  u32 gr = get_group_id(0);
  u32 me = get_local_id(0);

  u32 H = BIG_HEIGHT;
#if WMUL == 1
  u32 lowMe = me;
  u32 line = gr;
#else
  u32 lowMe = me % G_W;           // lane-id in one of the WMUL sub-workgroups.
  u32 line = gr * WMUL + me / G_W;
#endif
  if (line >= H) line -= H;

  setPriority(3);

  dependentLaunchWait();   // Previous kernel was fftMiddleOutFP32

  readCarryFusedLines(in, u, gr, me, line, lowMe);

// Try this weird FFT_width call that adds a "hidden zero" when unrolling.  This prevents the compiler from finding
// common sub-expressions to re-use in the second fft_WIDTH call.  Re-using this data requires dozens of VGPRs
// which causes a terrible reduction in occupancy.
  u32 zerohack = ZEROHACK_W * (u32) get_group_id(0) / 131072;
  fft_WIDTH1(lds + zerohack, u, smallTrig + zerohack, WMUL, lowMe);

  Word2 wu[NW];
  u32 me_frac_bits = fracBits(lowMe * H * 2);
#if !NVIDIAGPU || CUDA_BACKEND
  F2 weights = fancyMul(TFLOAD(&THREAD_WEIGHTS[lowMe]), TSLOAD(&THREAD_WEIGHTS[G_W + line]));
  u32 line_frac_bits = fracBits(line * 2);
  u32 base_frac_bits = me_frac_bits + line_frac_bits;
  weights.x = optionalDouble(weights.x, base_frac_bits > line_frac_bits);
  weights.y = optionalHalve(weights.y, base_frac_bits > line_frac_bits);
#else
  F2 weights = fancyMul(TFLOAD(&THREAD_WEIGHTS[lowMe]), CONST_THREAD_WEIGHTS[line % 64]);
  u32 partialLine_frac_bits = fracBits((line % 64) * 2);
  u32 base_frac_bits = me_frac_bits + partialLine_frac_bits;
  weights.x = optionalDouble(weights.x, base_frac_bits > partialLine_frac_bits);
  weights.y = optionalHalve(weights.y, base_frac_bits > partialLine_frac_bits);
  weights = fancyMul(weights, CONST_THREAD_WEIGHTS[64 + line / 64]);
  partialLine_frac_bits = fracBits(((line / 64) * 64) * 2);
  base_frac_bits = base_frac_bits + partialLine_frac_bits;
  weights.x = optionalDouble(weights.x, base_frac_bits > partialLine_frac_bits);
  weights.y = optionalHalve(weights.y, base_frac_bits > partialLine_frac_bits);
#endif

  P(CFcarry) carryShuttlePtr = (P(CFcarry)) carryShuttle;
  CFcarry carry[NW+1];

  float roundMax = 0;
  float carryMax = 0;

  // Calculate the most significant 32-bits of FRAC_BPW * the word index (it's the same as base_frac_bits).
  u32 word_index = (lowMe * H + line) * 2;
  const u32 frac_bits_bigstep = fracBits(G_W * H * 2 - 1);

  // Apply the inverse weights and carry propagate pairs to generate the output carries

  F invBase = weights.x, invBase2 = invBase + invBase;     // Pre-doubled: fancyMul(2a, b) is exactly 2 * fancyMul(a, b)
  u32 frac_bits = base_frac_bits;
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (u32 i = 0; i < NW; ++i) {
    F invWeight1 = i == 0 ? invBase : fancyMul(frac_bits > base_frac_bits ? invBase2 : invBase, iweightStep(i));
    F invWeight2 = optionalDouble(fancyMul(invWeight1, IWEIGHT_STEP), frac_bits + FRAC_BPW_HI > FRAC_BPW_HI);
    frac_bits += FRAC_BPW_HI;

    // Generate big-word/little-word flags
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
    bool biglit1 = frac_bits >= -FRAC_BPW_HI;   // Same as frac_bits + FRAC_BPW_HI <= FRAC_BPW_HI;

    // Apply the inverse weights, optionally compute roundoff error, and convert to integer.  Also apply MUL3 here.
    // Then propagate carries through two words (the first carry does not have to be accurately calculated because it will
    // be accurately calculated by carryFinal later on).  The second carry must be accurate for output to the carry shuttle.
    wu[i] = weightAndCarryPairSloppy(SWAP_XY(u[i]), U2(invWeight1, invWeight2),
                      // For an LL test, add -2 as the very initial "carry in"
                      // We'd normally use logical &&, but the compiler whines with warning and bitwise fixes it
                      (LL & (i == 0) & (line==0) & (me == 0)) ? -2 : 0, biglit0, biglit1, &carry[i], &roundMax, &carryMax);

    // Generate frac_bits for next pair
    frac_bits += frac_bits_bigstep;
  }

  // Write out our carries for the last line in this group. Only groups 0 to H/WMUL-1 need to write carries out.
  // Group H/WMUL is a duplicate of group 0 (producing the same results) so we don't care about that group writing out,
  // but it's fine either way.
  // AMD's OpenCL Windows compiler generates warnings about always true if statements for WMUL-1.  So instead an #if is required
#if WMUL == 1
  if (gr < H) {
#else
  if (gr < H / WMUL && me >= (WMUL-1) * G_W) {
#endif
    for (i32 i = 0; i < NW; ++i) { CSSTORE(&carryShuttlePtr[gr * WIDTH + CarryShuttleAccess(lowMe, i)], carry[i]); }

    // Tell next group that its carries are ready
    csReleaseFence();
#if !OLD_FENCE
    sync();   // Make sure all lanes have completed the CSSTORE
    if (lowMe % READY_LANES == 0) { 
      u32 pos = gr * READY_PER_LINE + lowMe / READY_LANES;
      atomic_store((global atomic_uint *) &ready[pos], 1);
    }
#endif
  }

#if OLD_FENCE
  // Order the carry stores ahead of the ready flag.  This barrier must be reached by every work-item of the
  // workgroup: gr is uniform, but "me >= (WMUL-1) * G_W" is not, and a barrier under divergent control flow
  // is undefined.  No barrier is needed when a sub-workgroup is a single wavefront.
  if (gr < H / WMUL) {
    bar(G_W);
#if WMUL == 1
    if (lowMe == 0) { atomic_store((global atomic_uint *) &ready[gr], 1); }
#else
    if (me >= (WMUL-1) * G_W && lowMe == 0) { atomic_store((global atomic_uint *) &ready[gr], 1); }
#endif
  }
#endif

  // Group zero will be redone when gr == H / WMUL
  if (gr == 0) { signalLinesRead(ready); return; }

  // Do some work while our carries may not be ready
  setPriority(0);

#if ROE
  updateStats((local u32 *) lds, G_W * WMUL, H / WMUL, bufROE, roundMax);
#elif STATS & (1 << MUL3)
  updateStats((local u32 *) lds, G_W * WMUL, H / WMUL, bufROE, carryMax);
#endif

  // Shuffle carries up
  shufl_carries_up(lds, carry, me, lowMe);

  // Wait until our carries are ready.  The barrier below must be reached by every work-item of the
  // workgroup, so the spin-wait and the barrier sit outside the "me < G_W" guard.
#if OLD_FENCE
  if (me == 0) { do { spin(); } while(!atomic_load_explicit((global atomic_uint *) &ready[gr - 1], memory_order_relaxed, memory_scope_device)); }
  bar();
#endif
  if (me < G_W) {
#if OLD_FENCE
    csAcquireFence();
    // Clear carry ready flag for next iteration
    if (me == 0) ready[gr - 1] = 0;
#else
    u32 pos = (gr - 1) * READY_PER_LINE + me / READY_LANES;
    if (me % READY_LANES == 0) {
      do { spin(); } while(atomic_load_explicit((global atomic_uint *) &ready[pos], memory_order_relaxed, memory_scope_device) == 0);
    }
    sync();
    csAcquireFence();
    // Clear carry ready flag for next iteration
    if (me % READY_LANES == 0) ready[(gr - 1) * READY_PER_LINE + me / READY_LANES] = 0;
#endif
    setPriority(1);
  }

#if !OLD_FENCE
  // For the last group the carry reading is shifted, so the per-wavefront ready flags are not enough and a
  // barrier is needed.  gr is uniform but "me < G_W" is not, so the barrier is taken outside that guard and
  // the shuttle reads resume in a second "me < G_W" block.
  if (gr >= H / WMUL) { bar(); }
#endif

  if (me < G_W) {

    // Read from the carryShuttle carries produced by the previous WIDTH group.  Rotate carries from the last WIDTH line.
    // The new carry layout lets the AMD compiler generate global_load_dwordx4 instructions.
    if (gr < H / WMUL) {
      #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
      for (i32 i = 0; i < NW; ++i) {
        carry[i] = CSLOAD(&carryShuttlePtr[(gr - 1) * WIDTH + CarryShuttleAccess(me, i)]);
      }
    } else {

      #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
      for (i32 i = 0; i < NW; ++i) {
        carry[i] = CSLOAD(&carryShuttlePtr[(gr - 1) * WIDTH + CarryShuttleAccess((me + G_W - 1) % G_W, i) /* ((me!=0) + NW - 1 + i) % NW*/]);
      }

      if (me == 0) {
        carry[NW] = carry[NW-1];
        for (i32 i = NW-1; i; --i) { carry[i] = carry[i-1]; }
        carry[0] = carry[NW];
      }
    }
  }

  // Apply each 32 or 64 bit carry to the 2 words
  F base = weights.y, baseHalf = base * 0.5f;              // Pre-halved: fancyMul(a/2, b) is exactly fancyMul(a, b) / 2
  frac_bits = base_frac_bits;
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (i32 i = 0; i < NW; ++i) {
    // Calculate inverse weights
    F weight1 = i == 0 ? base : fancyMul(frac_bits > base_frac_bits ? baseHalf : base, fweightStep(i));
    F weight2 = optionalHalve(fancyMul(weight1, WEIGHT_STEP), frac_bits + FRAC_BPW_HI > FRAC_BPW_HI);
    frac_bits += FRAC_BPW_HI;
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
    wu[i] = carryFinal(wu[i], carry[i], biglit0);
    // With FUSE_WEIGHT_BUTTERFLY the "high" half's weights are parked here and applied by FMA in the first butterfly below
    if (!FUSE_WEIGHT_BUTTERFLY || i < NW/2) u[i] = U2(weight1 * wu[i].x, weight2 * wu[i].y); else u[i] = U2(weight1, weight2);

    // Generate frac_bits for next pair
    frac_bits += frac_bits_bigstep;
  }

  // To save a few F32 ops we do the first butterfly of the radix-4 or radix-8 step here using FMA to apply half of the weights (see FFT64 above).
  if (FUSE_WEIGHT_BUTTERFLY) {
    for (i32 i = 0; i < NW/2; ++i) {
      F2 weights = u[i + NW/2];                                   // The weights of the high half, parked in u above
      u[i + NW/2] = U2((F) wu[i + NW/2].x, (F) wu[i + NW/2].y);   // The FFT values to apply the weights to are in wu.
      X2ad(u[i], u[i + NW/2], weights);                         // Compute u[i] +/- weights * u[i+NW/2]
    }
  }

  dependentLaunch();   // Next kernel will be fftMiddleInFP32

  fft_WIDTH2(lds, u, smallTrig, WMUL, lowMe);
  if (gr == H / WMUL) { waitLinesRead(ready); }
  writeCarryFusedLines(u, out, gr, me, line, lowMe);
}


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M31^2)           */
/**************************************************************************/

#elif FFT_TYPE == FFT31

// The "carryFused" is equivalent to the sequence: fftW, carryA, carryB, fftPremul.
// It uses "stairway forwarding" (forwarding carry data from one workgroup to the next)
KERNEL_CAP(G_W * WMUL) carryFused(PA_CF(GF31) out, CPA_CF(GF31) in, P(i64) carryShuttle, P(u32) ready, TrigGF31 smallTrig, P(uint) bufROE,
                                  NttWtTab nttWeights) {
  local GF31 lds[LDS_BYTES(WMUL) / sizeof(GF31)];
  LDSinit(lds, WMUL);

  GF31 u[NW];

  u32 gr = get_group_id(0);
  u32 me = get_local_id(0);

  u32 H = BIG_HEIGHT;
#if WMUL == 1
  u32 lowMe = me;
  u32 line = gr;
#else
  u32 lowMe = me % G_W;           // lane-id in one of the WMUL sub-workgroups.
  u32 line = gr * WMUL + me / G_W;
#endif
  if (line >= H) line -= H;

  setPriority(3);

  dependentLaunchWait();   // Previous kernel was fftMiddleOutGF31

  readCarryFusedLines(in, u, gr, me, line, lowMe);

// Try this weird FFT_width call that adds a "hidden zero" when unrolling.  This prevents the compiler from finding
// common sub-expressions to re-use in the second fft_WIDTH call.  Re-using this data requires dozens of VGPRs
// which causes a terrible reduction in occupancy.
  u32 zerohack = ZEROHACK_W * (u32) get_group_id(0) / 131072;
  fft_WIDTH1(lds + zerohack, u, smallTrig + zerohack, WMUL, lowMe);

  Word2 wu[NW];

  P(CFcarry) carryShuttlePtr = (P(CFcarry)) carryShuttle;
  CFcarry carry[NW+1];

  u32 roundMax = 0;
  float carryMax = 0;

  u32 word_index = (lowMe * H + line) * 2;

  // Weight is 2^[ceil(qj / n) - qj/n] where j is the word index, q is the Mersenne exponent, and n is the number of words.
  // Weights can be applied with shifts because 2 is the 60th root GF31.
  // Let s be the shift amount for word 1.  The shift amount for word x is ceil(x * (s - 1) + num_big_words_less_than_x) % 31.
  const u32 log2_root_two = LOG2_ROOT_TWO31;
  const u32 bigword_weight_shift = (NWORDS - EXP % NWORDS) * log2_root_two % 31;
  const u32 bigword_weight_shift_minus1 = (bigword_weight_shift + 30) % 31;

  // Derive the big vs. little flags from the fractional number of bits in each word.
  // Create a 64-bit counter that tracks both weight shifts and frac_bits (adding 0xFFFFFFFF to effect the ceil operation required for weight shift).
  union { uint2 a; u64 b; } combo;
#define frac_bits       combo.a[0]
#define weight_shift    combo.a[1]
#define combo_counter   combo.b

  const u64 combo_step = make_u64(bigword_weight_shift_minus1, FRAC_BPW_HI);
  const u64 combo_bigstep = (comboFracBits(G_W * H * 2 - 1) + make_u64((G_W * H * 2 - 1) * bigword_weight_shift_minus1, 0)) % ((u64) 31 << 32);
  combo_counter = comboFracBits(word_index) + make_u64(word_index * bigword_weight_shift_minus1 + NTT_INV_SHIFT(31), 0xFFFFFFFF);
  weight_shift = weight_shift % 31;
  // The first loop's shifts are k + NTT_INV_SHIFT, the second's k + NTT_FWD_SHIFT (see weight.cl)

  // Apply the inverse weights and carry propagate pairs to generate the output carries

  // With NTT_WEIGHT_TABLE the weight shifts and big-word flags come from the table (see weight.cl) and the counters go unused
  u32 ntwIdx = line * WIDTH + lowMe;
  u32 ntwKept[NW];
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (u32 i = 0; i < NW; ++i) {
    u32 ntwE = 0;
    if (NTT_WEIGHT_TABLE) { ntwE = ntwKept[i] = ntwLoad1(nttWeights, ntwIdx, i); }
#if PFA
    combo_counter = pfaComboI(lowMe, i, line, 31, bigword_weight_shift_minus1, NTT_INV_SHIFT(31));
#endif
    // Generate the second weight shift
    u32 weight_shift0 = weight_shift;
    combo_counter += combo_step;
    if (weight_shift > 31) weight_shift -= 31;
    u32 weight_shift1 = weight_shift;

    // Generate big-word/little-word flags
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
    bool biglit1 = frac_bits >= -FRAC_BPW_HI;   // Same as frac_bits + FRAC_BPW_HI <= FRAC_BPW_HI;
    if (NTT_WEIGHT_TABLE) {
      weight_shift0 = ntwShr31(ntwE, 0); weight_shift1 = ntwShr31(ntwE, 1);
      biglit0 = ntwE & NTW_BIG0; biglit1 = ntwE & NTW_BIG1;
    }

    // Apply the inverse weights, optionally compute roundoff error, and convert to integer.  Also apply MUL3 here.
    // Then propagate carries through two words (the first carry does not have to be accurately calculated because it will
    // be accurately calculated by carryFinal later on).  The second carry must be accurate for output to the carry shuttle.
    wu[i] = weightAndCarryPairSloppy(SWAP_XY(u[i]), weight_shift0, weight_shift1,
                      // For an LL test, add -2 as the very initial "carry in"
                      // We'd normally use logical &&, but the compiler whines with warning and bitwise fixes it
                      (LL & (i == 0) & (line==0) & (me == 0)) ? -2 : 0, biglit0, biglit1, &carry[i], &roundMax, &carryMax);

    // Generate weight shifts and frac_bits for next pair
    combo_counter += combo_bigstep;
    if (weight_shift > 31) weight_shift -= 31;
  }
  // Restart the counter for the second loop.  Recomputed rather than saved before the first:  4:512:8:512 carryFused on an RTX 5080
  // 121 us vs 129, and with NTT_WEIGHT_TABLE both loops start from the same counter, which the compiler then keeps live across the
  // FFT with all of the first loop's shifts and flags (253 us)
  combo_counter = comboFracBits(word_index) + make_u64(word_index * bigword_weight_shift_minus1 + NTT_FWD_SHIFT(31), 0xFFFFFFFF);
  weight_shift = weight_shift % 31;

  // Write out our carries for the last line in this group. Only groups 0 to H/WMUL-1 need to write carries out.
  // Group H/WMUL is a duplicate of group 0 (producing the same results) so we don't care about that group writing out,
  // but it's fine either way.
  // AMD's OpenCL Windows compiler generates warnings about always true if statements for WMUL-1.  So instead an #if is required
#if WMUL == 1
  if (gr < H) {
#else
  if (gr < H / WMUL && me >= (WMUL-1) * G_W) {
#endif
    for (i32 i = 0; i < NW; ++i) { CSSTORE(&carryShuttlePtr[gr * WIDTH + CarryShuttleAccess(lowMe, i)], carry[i]); }

    // Tell next group that its carries are ready
    csReleaseFence();
#if !OLD_FENCE
    sync();   // Make sure all lanes have completed the CSSTORE
    if (lowMe % READY_LANES == 0) {
      u32 pos = gr * READY_PER_LINE + lowMe / READY_LANES;
      atomic_store((global atomic_uint *) &ready[pos], 1);
    }
#endif
  }

#if OLD_FENCE
  // Order the carry stores ahead of the ready flag.  This barrier must be reached by every work-item of the
  // workgroup: gr is uniform, but "me >= (WMUL-1) * G_W" is not, and a barrier under divergent control flow
  // is undefined.  No barrier is needed when a sub-workgroup is a single wavefront.
  if (gr < H / WMUL) {
    bar(G_W);
#if WMUL == 1
    if (lowMe == 0) { atomic_store((global atomic_uint *) &ready[gr], 1); }
#else
    if (me >= (WMUL-1) * G_W && lowMe == 0) { atomic_store((global atomic_uint *) &ready[gr], 1); }
#endif
  }
#endif

  // Group zero will be redone when gr == H / WMUL
  if (gr == 0) { signalLinesRead(ready); return; }

  // The redo of line 0 takes its carries from column x - 1 of the last line.  With PFA so do the other lines that are multiples of PFA_BH.
#if PFA
  bool rotatedCarries = pfaRotatedLine(gr * WMUL);
#else
  bool rotatedCarries = gr >= H / WMUL;
#endif

  // Do some work while our carries may not be ready
  setPriority(0);

#if ROE
  float fltRoundMax = (float) roundMax / (float) M31;      // For speed, roundoff was computed as 32-bit integer.  Convert to float.
  updateStats((local u32 *) lds, G_W * WMUL, H / WMUL, bufROE, fltRoundMax);
#elif STATS & (1 << MUL3)
  updateStats((local u32 *) lds, G_W * WMUL, H / WMUL, bufROE, carryMax);
#endif

  // Shuffle carries up
  shufl_carries_up(lds, carry, me, lowMe);

  // Wait until our carries are ready.  The barrier below must be reached by every work-item of the
  // workgroup, so the spin-wait and the barrier sit outside the "me < G_W" guard.
#if OLD_FENCE
  if (me == 0) { do { spin(); } while(!atomic_load_explicit((global atomic_uint *) &ready[gr - 1], memory_order_relaxed, memory_scope_device)); }
  bar();
#endif
  if (me < G_W) {
#if OLD_FENCE
    csAcquireFence();
    // Clear carry ready flag for next iteration
    if (me == 0) ready[gr - 1] = 0;
#else
    u32 pos = (gr - 1) * READY_PER_LINE + me / READY_LANES;
    if (me % READY_LANES == 0) {
      do { spin(); } while(atomic_load_explicit((global atomic_uint *) &ready[pos], memory_order_relaxed, memory_scope_device) == 0);
    }
    sync();
    csAcquireFence();
    // Clear carry ready flag for next iteration
    if (me % READY_LANES == 0) ready[(gr - 1) * READY_PER_LINE + me / READY_LANES] = 0;
#endif
    setPriority(1);
  }

#if !OLD_FENCE
  // For the last group the carry reading is shifted, so the per-wavefront ready flags are not enough and a
  // barrier is needed.  gr is uniform but "me < G_W" is not, so the barrier is taken outside that guard and
  // the shuttle reads resume in a second "me < G_W" block.
  if (rotatedCarries) { bar(); }
#endif

  if (me < G_W) {

    // Read from the carryShuttle carries produced by the previous WIDTH group.  Rotate carries from the last WIDTH line.
    if (!rotatedCarries) {
      #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
      for (i32 i = 0; i < NW; ++i) {
        carry[i] = CSLOAD(&carryShuttlePtr[(gr - 1) * WIDTH + CarryShuttleAccess(me, i)]);
      }
    } else {

      #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
      for (i32 i = 0; i < NW; ++i) {
        carry[i] = CSLOAD(&carryShuttlePtr[(gr - 1) * WIDTH + CarryShuttleAccess((me + G_W - 1) % G_W, i) /* ((me!=0) + NW - 1 + i) % NW*/]);
      }

      if (me == 0) {
        carry[NW] = carry[NW-1];
        for (i32 i = NW-1; i; --i) { carry[i] = carry[i-1]; }
        carry[0] = carry[NW];
      }
    }
  }

  // Apply each 32 or 64 bit carry to the 2 words.  Apply weights.
  if (NTT_WEIGHT_TABLE == 2) { OPAQUE(ntwIdx); }
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (i32 i = 0; i < NW; ++i) {
    u32 ntwE = 0;
    if (NTT_WEIGHT_TABLE) { ntwE = ntwLoad2(nttWeights, ntwIdx, i, ntwKept[i]); }
#if PFA
    combo_counter = pfaComboI(lowMe, i, line, 31, bigword_weight_shift_minus1, NTT_FWD_SHIFT(31));
#endif
    // Generate the second weight shift
    u32 weight_shift0 = weight_shift;
    combo_counter += combo_step;
    if (weight_shift > 31) weight_shift -= 31;
    u32 weight_shift1 = weight_shift;
    // Generate big-word/little-word flag, propagate final carry
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
    if (NTT_WEIGHT_TABLE) {
      weight_shift0 = ntwShr31(ntwE, 0); weight_shift1 = ntwShr31(ntwE, 1);
      biglit0 = ntwE & NTW_BIG0;
    }
    wu[i] = carryFinal(wu[i], carry[i], biglit0);
    u[i] = U2(shl(make_Z31(wu[i].x), weight_shift0), shl(make_Z31(wu[i].y), weight_shift1));
    // Generate weight shifts and frac_bits for next pair
    combo_counter += combo_bigstep;
    if (weight_shift > 31) weight_shift -= 31;
  }

  dependentLaunch();   // Next kernel will be fftMiddleInGF31

  fft_WIDTH2(lds, u, smallTrig, WMUL, lowMe);
  if (gr == H / WMUL) { waitLinesRead(ready); }
  writeCarryFusedLines(u, out, gr, me, line, lowMe);
}


/**************************************************************************/
/*          Similar to above, but for an NTT based on GF(M61^2)           */
/**************************************************************************/

#elif FFT_TYPE == FFT61

// The "carryFused" is equivalent to the sequence: fftW, carryA, carryB, fftPremul.
// It uses "stairway forwarding" (forwarding carry data from one workgroup to the next)
KERNEL_CAP(G_W * WMUL) carryFused(PA_CF(GF61) out, CPA_CF(GF61) in, P(i64) carryShuttle, P(u32) ready, TrigGF61 smallTrig, P(uint) bufROE,
                                  NttWtTab nttWeights) {
  local GF61 lds[LDS_BYTES(WMUL) / sizeof(GF61)];
  LDSinit(lds, WMUL);

  GF61 u[NW];

  u32 gr = get_group_id(0);
  u32 me = get_local_id(0);

  u32 H = BIG_HEIGHT;
#if WMUL == 1
  u32 lowMe = me;
  u32 line = gr;
#else
  u32 lowMe = me % G_W;           // lane-id in one of the WMUL sub-workgroups.
  u32 line = gr * WMUL + me / G_W;
#endif
  if (line >= H) line -= H;

  setPriority(3);

  dependentLaunchWait();   // Previous kernel was fftMiddleOutGF61

  readCarryFusedLines(in, u, gr, me, line, lowMe);

// Try this weird FFT_width call that adds a "hidden zero" when unrolling.  This prevents the compiler from finding
// common sub-expressions to re-use in the second fft_WIDTH call.  Re-using this data requires dozens of VGPRs
// which causes a terrible reduction in occupancy.
  u32 zerohack = ZEROHACK_W * (u32) get_group_id(0) / 131072;
  fft_WIDTH1(lds + zerohack, u, smallTrig + zerohack, WMUL, lowMe);

  Word2 wu[NW];

  P(CFcarry) carryShuttlePtr = (P(CFcarry)) carryShuttle;
  CFcarry carry[NW+1];

  u32 roundMax = 0;
  float carryMax = 0;

  u32 word_index = (lowMe * H + line) * 2;

  // Weight is 2^[ceil(qj / n) - qj/n] where j is the word index, q is the Mersenne exponent, and n is the number of words.
  // Weights can be applied with shifts because 2 is the 60th root GF61.
  // Let s be the shift amount for word 1.  The shift amount for word x is ceil(x * (s - 1) + num_big_words_less_than_x) % 61.
  const u32 log2_root_two = LOG2_ROOT_TWO61;
  const u32 bigword_weight_shift = (NWORDS - EXP % NWORDS) * log2_root_two % 61;
  u32 bigword_weight_shift_minus1 = (bigword_weight_shift + 60) % 61;
  HIDE_ZERO(bigword_weight_shift_minus1);

  // Derive the big vs. little flags from the fractional number of bits in each word.
  // Create a 64-bit counter that tracks both weight shifts and frac_bits (adding 0xFFFFFFFF to effect the ceil operation required for weight shift).
  union { uint2 a; u64 b; } combo;
#define frac_bits       combo.a[0]
#define weight_shift    combo.a[1]
#define combo_counter   combo.b

  const u64 combo_step = make_u64(bigword_weight_shift_minus1, FRAC_BPW_HI);
  const u64 combo_bigstep = (comboFracBits(G_W * H * 2 - 1) + make_u64((G_W * H * 2 - 1) * bigword_weight_shift_minus1, 0)) % ((u64) 61 << 32);
  combo_counter = comboFracBits(word_index) + make_u64(word_index * bigword_weight_shift_minus1 + NTT_INV_SHIFT(61), 0xFFFFFFFF);
  weight_shift = weight_shift % 61;
  // The first loop's shifts are k + NTT_INV_SHIFT, the second's k + NTT_FWD_SHIFT (see weight.cl)

  // Apply the inverse weights and carry propagate pairs to generate the output carries

  // With NTT_WEIGHT_TABLE the weight shifts and big-word flags come from the table (see weight.cl) and the counters go unused
  u32 ntwIdx = line * WIDTH + lowMe;
  u32 ntwKept[NW];
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (u32 i = 0; i < NW; ++i) {
    u32 ntwE = 0;
    if (NTT_WEIGHT_TABLE) { ntwE = ntwKept[i] = ntwLoad1(nttWeights, ntwIdx, i); }
#if PFA
    combo_counter = pfaComboI(lowMe, i, line, 61, bigword_weight_shift_minus1, NTT_INV_SHIFT(61));
#endif
    // Generate the second weight shift
    u32 weight_shift0 = weight_shift;
    combo_counter += combo_step;
    if (weight_shift > 61) weight_shift -= 61;
    u32 weight_shift1 = weight_shift;

    // Generate big-word/little-word flags
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
    bool biglit1 = frac_bits >= -FRAC_BPW_HI;   // Same as frac_bits + FRAC_BPW_HI <= FRAC_BPW_HI;
    if (NTT_WEIGHT_TABLE) {
      weight_shift0 = ntwShr61(ntwE, 0); weight_shift1 = ntwShr61(ntwE, 1);
      biglit0 = ntwE & NTW_BIG0; biglit1 = ntwE & NTW_BIG1;
    }

    // Apply the inverse weights, optionally compute roundoff error, and convert to integer.  Also apply MUL3 here.
    // Then propagate carries through two words (the first carry does not have to be accurately calculated because it will
    // be accurately calculated by carryFinal later on).  The second carry must be accurate for output to the carry shuttle.
    wu[i] = weightAndCarryPairSloppy(SWAP_XY(u[i]), weight_shift0, weight_shift1,
                      // For an LL test, add -2 as the very initial "carry in"
                      // We'd normally use logical &&, but the compiler whines with warning and bitwise fixes it
                      (LL & (i == 0) & (line==0) & (me == 0)) ? -2 : 0, biglit0, biglit1, &carry[i], &roundMax, &carryMax);

    // Generate weight shifts and frac_bits for next pair
    combo_counter += combo_bigstep;
    if (weight_shift > 61) weight_shift -= 61;
  }
  // Restart the counter for the second loop.  Recomputed rather than saved before the first:  4:512:8:512 carryFused on an RTX 5080
  // 121 us vs 129, and with NTT_WEIGHT_TABLE both loops start from the same counter, which the compiler then keeps live across the
  // FFT with all of the first loop's shifts and flags (253 us)
  combo_counter = comboFracBits(word_index) + make_u64(word_index * bigword_weight_shift_minus1 + NTT_FWD_SHIFT(61), 0xFFFFFFFF);
  weight_shift = weight_shift % 61;

  // Write out our carries for the last line in this group. Only groups 0 to H/WMUL-1 need to write carries out.
  // Group H/WMUL is a duplicate of group 0 (producing the same results) so we don't care about that group writing out,
  // but it's fine either way.
  // AMD's OpenCL Windows compiler generates warnings about always true if statements for WMUL-1.  So instead an #if is required
#if WMUL == 1
  if (gr < H) {
#else
  if (gr < H / WMUL && me >= (WMUL-1) * G_W) {
#endif
    for (i32 i = 0; i < NW; ++i) { CSSTORE(&carryShuttlePtr[gr * WIDTH + CarryShuttleAccess(lowMe, i)], carry[i]); }

    // Tell next group that its carries are ready
    csReleaseFence();
#if !OLD_FENCE
    sync();   // Make sure all lanes have completed the CSSTORE
    if (lowMe % READY_LANES == 0) {
      u32 pos = gr * READY_PER_LINE + lowMe / READY_LANES;
      atomic_store((global atomic_uint *) &ready[pos], 1);
    }
#endif
  }

#if OLD_FENCE
  // Order the carry stores ahead of the ready flag.  This barrier must be reached by every work-item of the
  // workgroup: gr is uniform, but "me >= (WMUL-1) * G_W" is not, and a barrier under divergent control flow
  // is undefined.  No barrier is needed when a sub-workgroup is a single wavefront.
  if (gr < H / WMUL) {
    bar(G_W);
#if WMUL == 1
    if (lowMe == 0) { atomic_store((global atomic_uint *) &ready[gr], 1); }
#else
    if (me >= (WMUL-1) * G_W && lowMe == 0) { atomic_store((global atomic_uint *) &ready[gr], 1); }
#endif
  }
#endif

  // Group zero will be redone when gr == H / WMUL
  if (gr == 0) { signalLinesRead(ready); return; }

  // The redo of line 0 takes its carries from column x - 1 of the last line.  With PFA so do the other lines that are multiples of PFA_BH.
#if PFA
  bool rotatedCarries = pfaRotatedLine(gr * WMUL);
#else
  bool rotatedCarries = gr >= H / WMUL;
#endif

  // Do some work while our carries may not be ready
  setPriority(0);

#if ROE
  float fltRoundMax = (float) roundMax / (float) (M61 >> 32);      // For speed, roundoff was computed as 32-bit integer.  Convert to float.
  updateStats((local u32 *) lds, G_W * WMUL, H / WMUL, bufROE, fltRoundMax);
#elif STATS & (1 << MUL3)
  updateStats((local u32 *) lds, G_W * WMUL, H / WMUL, bufROE, carryMax);
#endif

  // Shuffle carries up
  shufl_carries_up(lds, carry, me, lowMe);

  // Wait until our carries are ready.  The barrier below must be reached by every work-item of the
  // workgroup, so the spin-wait and the barrier sit outside the "me < G_W" guard.
#if OLD_FENCE
  if (me == 0) { do { spin(); } while(!atomic_load_explicit((global atomic_uint *) &ready[gr - 1], memory_order_relaxed, memory_scope_device)); }
  bar();
#endif
  if (me < G_W) {
#if OLD_FENCE
    csAcquireFence();
    // Clear carry ready flag for next iteration
    if (me == 0) ready[gr - 1] = 0;
#else
    u32 pos = (gr - 1) * READY_PER_LINE + me / READY_LANES;
    if (me % READY_LANES == 0) {
      do { spin(); } while(atomic_load_explicit((global atomic_uint *) &ready[pos], memory_order_relaxed, memory_scope_device) == 0);
    }
    sync();
    csAcquireFence();
    // Clear carry ready flag for next iteration
    if (me % READY_LANES == 0) ready[(gr - 1) * READY_PER_LINE + me / READY_LANES] = 0;
#endif
    setPriority(1);
  }

#if !OLD_FENCE
  // For the last group the carry reading is shifted, so the per-wavefront ready flags are not enough and a
  // barrier is needed.  gr is uniform but "me < G_W" is not, so the barrier is taken outside that guard and
  // the shuttle reads resume in a second "me < G_W" block.
  if (rotatedCarries) { bar(); }
#endif

  if (me < G_W) {

    // Read from the carryShuttle carries produced by the previous WIDTH group.  Rotate carries from the last WIDTH line.
    // The new carry layout lets the AMD compiler generate global_load_dwordx4 instructions.
    if (!rotatedCarries) {
      #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
      for (i32 i = 0; i < NW; ++i) {
        carry[i] = CSLOAD(&carryShuttlePtr[(gr - 1) * WIDTH + CarryShuttleAccess(me, i)]);
      }
    } else {

      #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
      for (i32 i = 0; i < NW; ++i) {
        carry[i] = CSLOAD(&carryShuttlePtr[(gr - 1) * WIDTH + CarryShuttleAccess((me + G_W - 1) % G_W, i) /* ((me!=0) + NW - 1 + i) % NW*/]);
      }

      if (me == 0) {
        carry[NW] = carry[NW-1];
        for (i32 i = NW-1; i; --i) { carry[i] = carry[i-1]; }
        carry[0] = carry[NW];
      }
    }
  }

  // Apply each 32 or 64 bit carry to the 2 words.  Apply weights.
  if (NTT_WEIGHT_TABLE == 2) { OPAQUE(ntwIdx); }
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (i32 i = 0; i < NW; ++i) {
    u32 ntwE = 0;
    if (NTT_WEIGHT_TABLE) { ntwE = ntwLoad2(nttWeights, ntwIdx, i, ntwKept[i]); }
#if PFA
    combo_counter = pfaComboI(lowMe, i, line, 61, bigword_weight_shift_minus1, NTT_FWD_SHIFT(61));
#endif
    // Generate the second weight shift
    u32 weight_shift0 = weight_shift;
    combo_counter += combo_step;
    if (weight_shift > 61) weight_shift -= 61;
    u32 weight_shift1 = weight_shift;
    // Generate big-word/little-word flag, propagate final carry
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
    if (NTT_WEIGHT_TABLE) {
      weight_shift0 = ntwShr61(ntwE, 0); weight_shift1 = ntwShr61(ntwE, 1);
      biglit0 = ntwE & NTW_BIG0;
    }
    wu[i] = carryFinal(wu[i], carry[i], biglit0);
    u[i] = U2(shl(make_Z61(wu[i].x), weight_shift0), shl(make_Z61(wu[i].y), weight_shift1));
    // Generate weight shifts and frac_bits for next pair
    combo_counter += combo_bigstep;
    if (weight_shift > 61) weight_shift -= 61;
  }

  dependentLaunch();   // Next kernel will be fftMiddleInGF61

  fft_WIDTH2(lds, u, smallTrig, WMUL, lowMe);
  if (gr == H / WMUL) { waitLinesRead(ready); }
  writeCarryFusedLines(u, out, gr, me, line, lowMe);
}


/**************************************************************************/
/*    Similar to above, but for a hybrid FFT based on FP64 & GF(M31^2)    */
/**************************************************************************/

#elif FFT_TYPE == FFT6431

// The "carryFused" is equivalent to the sequence: fftW, carryA, carryB, fftPremul.
// It uses "stairway forwarding" (forwarding carry data from one workgroup to the next)
KERNEL_CAP(G_W * WMUL) carryFused(PA_CF(T2) out, CPA_CF(T2) in, P(i64) carryShuttle, P(u32) ready, Trig smallTrig,
                              ConstBigTab CONST_THREAD_WEIGHTS, BigTab THREAD_WEIGHTS, P(uint) bufROE) {
  local T2 lds[LDS_BYTES(WMUL) / sizeof(T2)];
  local GF31 *lds31 = (local GF31 *) lds;
  LDSinit(lds, WMUL);

  T2 u[NW];
  GF31 u31[NW];

  u32 gr = get_group_id(0);
  u32 me = get_local_id(0);

  u32 H = BIG_HEIGHT;
#if WMUL == 1
  u32 lowMe = me;
  u32 line = gr;
#else
  u32 lowMe = me % G_W;           // lane-id in one of the WMUL sub-workgroups.
  u32 line = gr * WMUL + me / G_W;
#endif
  if (line >= H) line -= H;

  CP(GF31) in31 = (CP(GF31)) (in + DISTGF31);
  P(GF31) out31 = (P(GF31)) (out + DISTGF31);
  TrigGF31 smallTrig31 = (TrigGF31) (smallTrig + DISTWTRIGGF31);

  setPriority(3);

// Try this weird FFT_width call that adds a "hidden zero" when unrolling.  This prevents the compiler from finding
// common sub-expressions to re-use in the second fft_WIDTH call.  Re-using this data requires dozens of VGPRs
// which causes a terrible reduction in occupancy.
  u32 zerohack = ZEROHACK_W * (u32) get_group_id(0) / 131072;

  dependentLaunchWait();   // Previous kernel was fftMiddleOutGF31

  readCarryFusedLines(in, u, gr, me, line, lowMe);
  fft_WIDTH1(lds + zerohack, u, smallTrig + zerohack, WMUL, lowMe);

  readCarryFusedLines(in31, u31, gr, me, line, lowMe);
  fft_WIDTH1(lds31 + zerohack, u31, smallTrig31 + zerohack, WMUL, lowMe);

  Word2 wu[NW];
#if !NVIDIAGPU || CUDA_BACKEND
  T2 weights = fancyMul(TFLOAD(&THREAD_WEIGHTS[lowMe]), TSLOAD(&THREAD_WEIGHTS[G_W + line]));
#else
  T2 weights = fancyMul(TFLOAD(&THREAD_WEIGHTS[lowMe]), CONST_THREAD_WEIGHTS[line % 64]);
  weights.x = optionalDouble(weights.x);
  weights.y = optionalHalve(weights.y);
  weights = fancyMul(weights, CONST_THREAD_WEIGHTS[64 + line / 64]);
#endif

  P(i64) carryShuttlePtr = (P(i64)) carryShuttle;
  i64 carry[NW+1];

  float roundMax = 0;
  float carryMax = 0;

  u32 word_index = (lowMe * H + line) * 2;

  // Weight is 2^[ceil(qj / n) - qj/n] where j is the word index, q is the Mersenne exponent, and n is the number of words.
  // Let s be the shift amount for word 1.  The shift amount for word x is ceil(x * (s - 1) + num_big_words_less_than_x) % 31.
  const u32 log2_root_two = LOG2_ROOT_TWO31;
  const u32 bigword_weight_shift = (NWORDS - EXP % NWORDS) * log2_root_two % 31;
  const u32 bigword_weight_shift_minus1 = (bigword_weight_shift + 30) % 31;

  // Derive the big vs. little flags from the fractional number of bits in each word.
  // Create a 64-bit counter that tracks both weight shifts and frac_bits (adding 0xFFFFFFFF to effect the ceil operation required for weight shift).
  union { uint2 a; u64 b; } combo;
#define frac_bits       combo.a[0]
#define weight_shift    combo.a[1]
#define combo_counter   combo.b

  const u64 combo_step = make_u64(bigword_weight_shift_minus1, FRAC_BPW_HI);
  const u64 combo_bigstep = (comboFracBits(G_W * H * 2 - 1) + make_u64((G_W * H * 2 - 1) * bigword_weight_shift_minus1, 0)) % ((u64) 31 << 32);
  combo_counter = comboFracBits(word_index) + make_u64(word_index * bigword_weight_shift_minus1 + NTT_INV_SHIFT(31), 0xFFFFFFFF);
  weight_shift = weight_shift % 31;
  // The first loop's shifts are k + NTT_INV_SHIFT, the second's k + NTT_FWD_SHIFT (see weight.cl)

  // Apply the inverse weights and carry propagate pairs to generate the output carries

  T invBase = optionalDouble(weights.x);
  // With NTT_WEIGHT_TABLE the weight shifts and big-word flags come from the table (see weight.cl) and the counters go unused
  NttWtTab nttWeights = (NttWtTab) (THREAD_WEIGHTS + (PFA ? WIDTH : G_W) + BIG_HEIGHT);   // after the FP weights
  u32 ntwIdx = line * WIDTH + lowMe;
  u32 ntwKept[NW];
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (u32 i = 0; i < NW; ++i) {
    u32 ntwE = 0;
    if (NTT_WEIGHT_TABLE) { ntwE = ntwKept[i] = ntwLoad1(nttWeights, ntwIdx, i); }
#if PFA
    combo_counter = pfaComboI(lowMe, i, line, 31, bigword_weight_shift_minus1, NTT_INV_SHIFT(31));
#endif
    // Generate the FP64 weights and second GF31 weight shift
    T invWeight1 = i == 0 ? invBase : optionalDouble(fancyMul(invBase, iweightStep(i)));
    T invWeight2 = optionalDouble(fancyMul(invWeight1, IWEIGHT_STEP));
#if PFA
    { T2 pw0, pw1; pfaWeightsI(lowMe, i, line, THREAD_WEIGHTS, &pw0, &pw1); invWeight1 = pw0.x; invWeight2 = pw1.x; }
#endif
    u32 weight_shift0 = weight_shift;
    combo_counter += combo_step;
    if (weight_shift > 31) weight_shift -= 31;
    u32 weight_shift1 = weight_shift;

    // Generate big-word/little-word flags
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
    bool biglit1 = frac_bits >= -FRAC_BPW_HI;   // Same as frac_bits + FRAC_BPW_HI <= FRAC_BPW_HI;
    if (NTT_WEIGHT_TABLE) {
      weight_shift0 = ntwShr31(ntwE, 0); weight_shift1 = ntwShr31(ntwE, 1);
      biglit0 = ntwE & NTW_BIG0; biglit1 = ntwE & NTW_BIG1;
    }

    // Apply the inverse weights, optionally compute roundoff error, and convert to integer.  Also apply MUL3 here.
    // Then propagate carries through two words (the first carry does not have to be accurately calculated because it will
    // be accurately calculated by carryFinal later on).  The second carry must be accurate for output to the carry shuttle.
    wu[i] = weightAndCarryPairSloppy(SWAP_XY(u[i]), SWAP_XY(u31[i]), invWeight1, invWeight2, weight_shift0, weight_shift1,
                      // For an LL test, add -2 as the very initial "carry in"
                      // We'd normally use logical &&, but the compiler whines with warning and bitwise fixes it
                      LL != 0, (LL & (i == 0) & (line==0) & (me == 0)) ? -2 : 0, biglit0, biglit1, &carry[i], &roundMax, &carryMax);

    // Generate weight shifts and frac_bits for next pair
    combo_counter += combo_bigstep;
    if (weight_shift > 31) weight_shift -= 31;
  }
  // Restart the counter for the second loop.  Recomputed rather than saved before the first:  4:512:8:512 carryFused on an RTX 5080
  // 121 us vs 129, and with NTT_WEIGHT_TABLE both loops start from the same counter, which the compiler then keeps live across the
  // FFT with all of the first loop's shifts and flags (253 us)
  combo_counter = comboFracBits(word_index) + make_u64(word_index * bigword_weight_shift_minus1 + NTT_FWD_SHIFT(31), 0xFFFFFFFF);
  weight_shift = weight_shift % 31;

  // Write out our carries for the last line in this group. Only groups 0 to H/WMUL-1 need to write carries out.
  // Group H/WMUL is a duplicate of group 0 (producing the same results) so we don't care about that group writing out,
  // but it's fine either way.
  // AMD's OpenCL Windows compiler generates warnings about always true if statements for WMUL-1.  So instead an #if is required
#if WMUL == 1
  if (gr < H) {
#else
  if (gr < H / WMUL && me >= (WMUL-1) * G_W) {
#endif
    for (i32 i = 0; i < NW; ++i) { CSSTORE(&carryShuttlePtr[gr * WIDTH + CarryShuttleAccess(lowMe, i)], carry[i]); }

    // Tell next group that its carries are ready
    csReleaseFence();
#if !OLD_FENCE
    sync();   // Make sure all lanes have completed the CSSTORE
    if (lowMe % READY_LANES == 0) {
      u32 pos = gr * READY_PER_LINE + lowMe / READY_LANES;
      atomic_store((global atomic_uint *) &ready[pos], 1);
    }
#endif
  }

#if OLD_FENCE
  // Order the carry stores ahead of the ready flag.  This barrier must be reached by every work-item of the
  // workgroup: gr is uniform, but "me >= (WMUL-1) * G_W" is not, and a barrier under divergent control flow
  // is undefined.  No barrier is needed when a sub-workgroup is a single wavefront.
  if (gr < H / WMUL) {
    bar(G_W);
#if WMUL == 1
    if (lowMe == 0) { atomic_store((global atomic_uint *) &ready[gr], 1); }
#else
    if (me >= (WMUL-1) * G_W && lowMe == 0) { atomic_store((global atomic_uint *) &ready[gr], 1); }
#endif
  }
#endif

  // Group zero will be redone when gr == H / WMUL
  if (gr == 0) { signalLinesRead(ready); return; }

  // The redo of line 0 takes its carries from column x - 1 of the last line.  With PFA so do the other lines that are multiples of PFA_BH.
#if PFA
  bool rotatedCarries = pfaRotatedLine(gr * WMUL);
#else
  bool rotatedCarries = gr >= H / WMUL;
#endif

  // Do some work while our carries may not be ready
  setPriority(0);

#if ROE
  updateStats((local u32 *) lds, G_W * WMUL, H / WMUL, bufROE, roundMax);
#elif STATS & (1 << MUL3)
  updateStats((local u32 *) lds, G_W * WMUL, H / WMUL, bufROE, carryMax);
#endif

  // Calculate inverse weights
  T base = optionalHalve(weights.y);
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (u32 i = 0; i < NW; ++i) {
    T weight1 = i == 0 ? base : optionalHalve(fancyMul(base, fweightStep(i)));
    T weight2 = optionalHalve(fancyMul(weight1, WEIGHT_STEP));
#if PFA
    { T2 pw0, pw1; pfaWeightsI(lowMe, i, line, THREAD_WEIGHTS, &pw0, &pw1); weight1 = pw0.y; weight2 = pw1.y; }
#endif
    u[i] = U2(weight1, weight2);
  }

  // Shuffle carries up
  shufl_carries_up(lds, carry, me, lowMe);

  // Wait until our carries are ready.  The barrier below must be reached by every work-item of the
  // workgroup, so the spin-wait and the barrier sit outside the "me < G_W" guard.
#if OLD_FENCE
  if (me == 0) { do { spin(); } while(!atomic_load_explicit((global atomic_uint *) &ready[gr - 1], memory_order_relaxed, memory_scope_device)); }
  bar();
#endif
  if (me < G_W) {
#if OLD_FENCE
    csAcquireFence();
    // Clear carry ready flag for next iteration
    if (me == 0) ready[gr - 1] = 0;
#else
    u32 pos = (gr - 1) * READY_PER_LINE + me / READY_LANES;
    if (me % READY_LANES == 0) {
      do { spin(); } while(atomic_load_explicit((global atomic_uint *) &ready[pos], memory_order_relaxed, memory_scope_device) == 0);
    }
    sync();
    csAcquireFence();
    // Clear carry ready flag for next iteration
    if (me % READY_LANES == 0) ready[(gr - 1) * READY_PER_LINE + me / READY_LANES] = 0;
#endif
    setPriority(1);
  }

#if !OLD_FENCE
  // For the last group the carry reading is shifted, so the per-wavefront ready flags are not enough and a
  // barrier is needed.  gr is uniform but "me < G_W" is not, so the barrier is taken outside that guard and
  // the shuttle reads resume in a second "me < G_W" block.
  if (rotatedCarries) { bar(); }
#endif

  if (me < G_W) {

    // Read from the carryShuttle carries produced by the previous WIDTH group.  Rotate carries from the last WIDTH line.
    // The new carry layout lets the AMD compiler generate global_load_dwordx4 instructions.
    if (!rotatedCarries) {
      #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
      for (i32 i = 0; i < NW; ++i) {
        carry[i] = CSLOAD(&carryShuttlePtr[(gr - 1) * WIDTH + CarryShuttleAccess(me, i)]);
      }
    } else {

      #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
      for (i32 i = 0; i < NW; ++i) {
        carry[i] = CSLOAD(&carryShuttlePtr[(gr - 1) * WIDTH + CarryShuttleAccess((me + G_W - 1) % G_W, i) /* ((me!=0) + NW - 1 + i) % NW*/]);
      }

      if (me == 0) {
        carry[NW] = carry[NW-1];
        for (i32 i = NW-1; i; --i) { carry[i] = carry[i-1]; }
        carry[0] = carry[NW];
      }
    }
  }

  // Apply each 32 or 64 bit carry to the 2 words.  Apply weights.
  if (NTT_WEIGHT_TABLE == 2) { OPAQUE(ntwIdx); }
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (i32 i = 0; i < NW; ++i) {
    u32 ntwE = 0;
    if (NTT_WEIGHT_TABLE) { ntwE = ntwLoad2(nttWeights, ntwIdx, i, ntwKept[i]); }
#if PFA
    combo_counter = pfaComboI(lowMe, i, line, 31, bigword_weight_shift_minus1, NTT_FWD_SHIFT(31));
#endif
    // Generate the second weight shift
    u32 weight_shift0 = weight_shift;
    combo_counter += combo_step;
    if (weight_shift > 31) weight_shift -= 31;
    u32 weight_shift1 = weight_shift;
    // Generate big-word/little-word flag, propagate final carry
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
    if (NTT_WEIGHT_TABLE) {
      weight_shift0 = ntwShr31(ntwE, 0); weight_shift1 = ntwShr31(ntwE, 1);
      biglit0 = ntwE & NTW_BIG0;
    }
    wu[i] = carryFinal(wu[i], carry[i], biglit0);
    if (!FUSE_WEIGHT_BUTTERFLY || i < NW/2) u[i] = U2(u[i].x * wu[i].x, u[i].y * wu[i].y);    // else applied in the first butterfly below
    u31[i] = U2(shl(make_Z31(wu[i].x), weight_shift0), shl(make_Z31(wu[i].y), weight_shift1));

    // Generate weight shifts and frac_bits for next pair
    combo_counter += combo_bigstep;
    if (weight_shift > 31) weight_shift -= 31;
  }

  // To save a few F64 ops we do the first butterfly of the radix-4 or radix-8 step here using FMA to apply half of the weights (see FFT64 above).
  if (FUSE_WEIGHT_BUTTERFLY) {
    for (i32 i = 0; i < NW/2; ++i) {
      T2 weights = u[i + NW/2];                                     // The weights are still in the high half of u
      u[i + NW/2] = U2((T) wu[i + NW/2].x, (T) wu[i + NW/2].y);     // The FFT values to apply the weights to are in wu.
      X2ad(u[i], u[i + NW/2], weights);                             // Compute u[i] +/- weights * u[i+NW/2]
    }
  }

  fft_WIDTH2(lds, u, smallTrig, WMUL, lowMe);
  if (gr == H / WMUL) { waitLinesRead(ready); }
  writeCarryFusedLines(u, out, gr, me, line, lowMe);

  dependentLaunch();   // Next kernel will be fftMiddleInFP32

  fft_WIDTH2(lds31, u31, smallTrig31, WMUL, lowMe);
  writeCarryFusedLines(u31, out31, gr, me, line, lowMe);
}


/**************************************************************************/
/*    Similar to above, but for a hybrid FFT based on FP32 & GF(M31^2)    */
/**************************************************************************/

#elif FFT_TYPE == FFT3231

// The "carryFused" is equivalent to the sequence: fftW, carryA, carryB, fftPremul.
// It uses "stairway forwarding" (forwarding carry data from one workgroup to the next)
KERNEL_CAP(G_W * WMUL) carryFused(PA_CF(T2) out, CPA_CF(T2) in, P(i64) carryShuttle, P(u32) ready, Trig smallTrig,
                              ConstBigTabFP32 CONST_THREAD_WEIGHTS, BigTabFP32 THREAD_WEIGHTS, P(uint) bufROE) {
  local F2 ldsF2[LDS_BYTES(WMUL) / sizeof(F2)];
  local GF31 *lds31 = (local GF31 *) ldsF2;
  LDSinit(ldsF2, WMUL);

  F2 uF2[NW];
  GF31 u31[NW];

  u32 gr = get_group_id(0);
  u32 me = get_local_id(0);

  u32 H = BIG_HEIGHT;
#if WMUL == 1
  u32 lowMe = me;
  u32 line = gr;
#else
  u32 lowMe = me % G_W;           // lane-id in one of the WMUL sub-workgroups.
  u32 line = gr * WMUL + me / G_W;
#endif
  if (line >= H) line -= H;

  CP(F2) inF2 = (CP(F2)) in;
  P(F2) outF2 = (P(F2)) out;
  TrigFP32 smallTrigF2 = (TrigFP32) smallTrig;
  CP(GF31) in31 = (CP(GF31)) (in + DISTGF31);
  P(GF31) out31 = (P(GF31)) (out + DISTGF31);
  TrigGF31 smallTrig31 = (TrigGF31) (smallTrig + DISTWTRIGGF31);

  setPriority(3);

// Try this weird FFT_width call that adds a "hidden zero" when unrolling.  This prevents the compiler from finding
// common sub-expressions to re-use in the second fft_WIDTH call.  Re-using this data requires dozens of VGPRs
// which causes a terrible reduction in occupancy.
  u32 zerohack = ZEROHACK_W * (u32) get_group_id(0) / 131072;

  dependentLaunchWait();   // Previous kernel was fftMiddleOutGF31

  readCarryFusedLines(inF2, uF2, gr, me, line, lowMe);
  fft_WIDTH1(ldsF2 + zerohack, uF2, smallTrigF2 + zerohack, WMUL, lowMe);

  readCarryFusedLines(in31, u31, gr, me, line, lowMe);
  fft_WIDTH1(lds31 + zerohack, u31, smallTrig31 + zerohack, WMUL, lowMe);

  Word2 wu[NW];
  u32 me_frac_bits = fracBits(lowMe * H * 2);
#if !NVIDIAGPU || CUDA_BACKEND
  F2 weights = fancyMul(TFLOAD(&THREAD_WEIGHTS[lowMe]), TSLOAD(&THREAD_WEIGHTS[G_W + line]));
  u32 line_frac_bits = fracBits(line * 2);
  u32 base_frac_bits = me_frac_bits + line_frac_bits;
  weights.x = optionalDouble(weights.x, base_frac_bits > line_frac_bits);
  weights.y = optionalHalve(weights.y, base_frac_bits > line_frac_bits);
#else
  F2 weights = fancyMul(TFLOAD(&THREAD_WEIGHTS[lowMe]), CONST_THREAD_WEIGHTS[line % 64]);
  u32 partialLine_frac_bits = fracBits((line % 64) * 2);
  u32 base_frac_bits = me_frac_bits + partialLine_frac_bits;
  weights.x = optionalDouble(weights.x, base_frac_bits > partialLine_frac_bits);
  weights.y = optionalHalve(weights.y, base_frac_bits > partialLine_frac_bits);
  weights = fancyMul(weights, CONST_THREAD_WEIGHTS[64 + line / 64]);
  partialLine_frac_bits = fracBits(((line / 64) * 64) * 2);
  base_frac_bits = base_frac_bits + partialLine_frac_bits;
  weights.x = optionalDouble(weights.x, base_frac_bits > partialLine_frac_bits);
  weights.y = optionalHalve(weights.y, base_frac_bits > partialLine_frac_bits);
#endif

  P(CFcarry) carryShuttlePtr = (P(CFcarry)) carryShuttle;
  CFcarry carry[NW+1];

  float roundMax = 0;
  float carryMax = 0;

  u32 word_index = (lowMe * H + line) * 2;

  // Weight is 2^[ceil(qj / n) - qj/n] where j is the word index, q is the Mersenne exponent, and n is the number of words.
  // Let s be the shift amount for word 1.  The shift amount for word x is ceil(x * (s - 1) + num_big_words_less_than_x) % 31.
  const u32 log2_root_two = LOG2_ROOT_TWO31;
  const u32 bigword_weight_shift = (NWORDS - EXP % NWORDS) * log2_root_two % 31;
  const u32 bigword_weight_shift_minus1 = (bigword_weight_shift + 30) % 31;

  // Derive the big vs. little flags from the fractional number of bits in each word.
  // Create a 64-bit counter that tracks both weight shifts and frac_bits (adding 0xFFFFFFFF to effect the ceil operation required for weight shift).
  union { uint2 a; u64 b; } combo;
#define frac_bits       combo.a[0]
#define weight_shift    combo.a[1]
#define combo_counter   combo.b

  const u64 combo_step = make_u64(bigword_weight_shift_minus1, FRAC_BPW_HI);
  const u64 combo_bigstep = (comboFracBits(G_W * H * 2 - 1) + make_u64((G_W * H * 2 - 1) * bigword_weight_shift_minus1, 0)) % ((u64) 31 << 32);
  combo_counter = comboFracBits(word_index) + make_u64(word_index * bigword_weight_shift_minus1 + NTT_INV_SHIFT(31), 0xFFFFFFFF);
  weight_shift = weight_shift % 31;
  // The first loop's shifts are k + NTT_INV_SHIFT, the second's k + NTT_FWD_SHIFT (see weight.cl)

  // Apply the inverse weights and carry propagate pairs to generate the output carries

  F invBase = weights.x, invBase2 = invBase + invBase;     // Pre-doubled: fancyMul(2a, b) is exactly 2 * fancyMul(a, b)
  // With NTT_WEIGHT_TABLE the weight shifts and big-word flags come from the table (see weight.cl) and the counters go unused
  NttWtTab nttWeights = (NttWtTab) (THREAD_WEIGHTS + (PFA ? WIDTH : G_W) + BIG_HEIGHT);   // after the FP weights
  u32 ntwIdx = line * WIDTH + lowMe;
  u32 ntwKept[NW];
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (u32 i = 0; i < NW; ++i) {
    u32 ntwE = 0;
    if (NTT_WEIGHT_TABLE) { ntwE = ntwKept[i] = ntwLoad1(nttWeights, ntwIdx, i); }
#if PFA
    combo_counter = pfaComboI(lowMe, i, line, 31, bigword_weight_shift_minus1, NTT_INV_SHIFT(31));
#endif
    // Generate the FP32 weights and second GF31 weight shift
    bool wrap = NTT_WEIGHT_TABLE ? (ntwE & NTW_WRAP) != 0 : frac_bits > base_frac_bits;
    bool wrap1 = NTT_WEIGHT_TABLE ? (ntwE & NTW_WRAP1) != 0 : frac_bits + FRAC_BPW_HI > FRAC_BPW_HI;
    F invWeight1 = i == 0 ? invBase : fancyMul(wrap ? invBase2 : invBase, iweightStep(i));
    F invWeight2 = optionalDouble(fancyMul(invWeight1, IWEIGHT_STEP), wrap1);
#if PFA
    { F2 pw0, pw1; if (NTT_WEIGHT_TABLE) { pfaWeightsIW(lowMe, i, line, THREAD_WEIGHTS, wrap, wrap1, &pw0, &pw1); }
      else { pfaWeightsI(lowMe, i, line, THREAD_WEIGHTS, &pw0, &pw1); } invWeight1 = pw0.x; invWeight2 = pw1.x; }
#endif
    u32 weight_shift0 = weight_shift;
    combo_counter += combo_step;
    if (weight_shift > 31) weight_shift -= 31;
    u32 weight_shift1 = weight_shift;

    // Generate big-word/little-word flags
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
    bool biglit1 = frac_bits >= -FRAC_BPW_HI;   // Same as frac_bits + FRAC_BPW_HI <= FRAC_BPW_HI;
    if (NTT_WEIGHT_TABLE) {
      weight_shift0 = ntwShr31(ntwE, 0); weight_shift1 = ntwShr31(ntwE, 1);
      biglit0 = ntwE & NTW_BIG0; biglit1 = ntwE & NTW_BIG1;
    }

    // Apply the inverse weights, optionally compute roundoff error, and convert to integer.  Also apply MUL3 here.
    // Then propagate carries through two words (the first carry does not have to be accurately calculated because it will
    // be accurately calculated by carryFinal later on).  The second carry must be accurate for output to the carry shuttle.
    wu[i] = weightAndCarryPairSloppy(SWAP_XY(uF2[i]), SWAP_XY(u31[i]), invWeight1, invWeight2, weight_shift0, weight_shift1,
                      // For an LL test, add -2 as the very initial "carry in"
                      // We'd normally use logical &&, but the compiler whines with warning and bitwise fixes it
                      (LL & (i == 0) & (line==0) & (me == 0)) ? -2 : 0, biglit0, biglit1, &carry[i], &roundMax, &carryMax);

    // Generate weight shifts and frac_bits for next pair
    combo_counter += combo_bigstep;
    if (weight_shift > 31) weight_shift -= 31;
  }
  // Restart the counter for the second loop.  Recomputed rather than saved before the first:  4:512:8:512 carryFused on an RTX 5080
  // 121 us vs 129, and with NTT_WEIGHT_TABLE both loops start from the same counter, which the compiler then keeps live across the
  // FFT with all of the first loop's shifts and flags (253 us)
  combo_counter = comboFracBits(word_index) + make_u64(word_index * bigword_weight_shift_minus1 + NTT_FWD_SHIFT(31), 0xFFFFFFFF);
  weight_shift = weight_shift % 31;

  // Write out our carries for the last line in this group. Only groups 0 to H/WMUL-1 need to write carries out.
  // Group H/WMUL is a duplicate of group 0 (producing the same results) so we don't care about that group writing out,
  // but it's fine either way.
  // AMD's OpenCL Windows compiler generates warnings about always true if statements for WMUL-1.  So instead an #if is required
#if WMUL == 1
  if (gr < H) {
#else
  if (gr < H / WMUL && me >= (WMUL-1) * G_W) {
#endif
    for (i32 i = 0; i < NW; ++i) { CSSTORE(&carryShuttlePtr[gr * WIDTH + CarryShuttleAccess(lowMe, i)], carry[i]); }

    // Tell next group that its carries are ready
    csReleaseFence();
#if !OLD_FENCE
    sync();   // Make sure all lanes have completed the CSSTORE
    if (lowMe % READY_LANES == 0) {
      u32 pos = gr * READY_PER_LINE + lowMe / READY_LANES;
      atomic_store((global atomic_uint *) &ready[pos], 1);
    }
#endif
  }

#if OLD_FENCE
  // Order the carry stores ahead of the ready flag.  This barrier must be reached by every work-item of the
  // workgroup: gr is uniform, but "me >= (WMUL-1) * G_W" is not, and a barrier under divergent control flow
  // is undefined.  No barrier is needed when a sub-workgroup is a single wavefront.
  if (gr < H / WMUL) {
    bar(G_W);
#if WMUL == 1
    if (lowMe == 0) { atomic_store((global atomic_uint *) &ready[gr], 1); }
#else
    if (me >= (WMUL-1) * G_W && lowMe == 0) { atomic_store((global atomic_uint *) &ready[gr], 1); }
#endif
  }
#endif

  // Group zero will be redone when gr == H / WMUL
  if (gr == 0) { signalLinesRead(ready); return; }

  // The redo of line 0 takes its carries from column x - 1 of the last line.  With PFA so do the other lines that are multiples of PFA_BH.
#if PFA
  bool rotatedCarries = pfaRotatedLine(gr * WMUL);
#else
  bool rotatedCarries = gr >= H / WMUL;
#endif

  // Do some work while our carries may not be ready
  setPriority(0);

#if ROE
  updateStats((local u32 *) ldsF2, G_W * WMUL, H / WMUL, bufROE, roundMax);
#elif STATS & (1 << MUL3)
  updateStats((local u32 *) ldsF2, G_W * WMUL, H / WMUL, bufROE, carryMax);
#endif

  // Shuffle carries up
  shufl_carries_up(ldsF2, carry, me, lowMe);

  // Wait until our carries are ready.  The barrier below must be reached by every work-item of the
  // workgroup, so the spin-wait and the barrier sit outside the "me < G_W" guard.
#if OLD_FENCE
  if (me == 0) { do { spin(); } while(!atomic_load_explicit((global atomic_uint *) &ready[gr - 1], memory_order_relaxed, memory_scope_device)); }
  bar();
#endif
  if (me < G_W) {
#if OLD_FENCE
    csAcquireFence();
    // Clear carry ready flag for next iteration
    if (me == 0) ready[gr - 1] = 0;
#else
    u32 pos = (gr - 1) * READY_PER_LINE + me / READY_LANES;
    if (me % READY_LANES == 0) {
      do { spin(); } while(atomic_load_explicit((global atomic_uint *) &ready[pos], memory_order_relaxed, memory_scope_device) == 0);
    }
    sync();
    csAcquireFence();
    // Clear carry ready flag for next iteration
    if (me % READY_LANES == 0) ready[(gr - 1) * READY_PER_LINE + me / READY_LANES] = 0;
#endif
    setPriority(1);
  }

#if !OLD_FENCE
  // For the last group the carry reading is shifted, so the per-wavefront ready flags are not enough and a
  // barrier is needed.  gr is uniform but "me < G_W" is not, so the barrier is taken outside that guard and
  // the shuttle reads resume in a second "me < G_W" block.
  if (rotatedCarries) { bar(); }
#endif

  if (me < G_W) {

    // Read from the carryShuttle carries produced by the previous WIDTH group.  Rotate carries from the last WIDTH line.
    // The new carry layout lets the AMD compiler generate global_load_dwordx4 instructions.
    if (!rotatedCarries) {
      #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
      for (i32 i = 0; i < NW; ++i) {
        carry[i] = CSLOAD(&carryShuttlePtr[(gr - 1) * WIDTH + CarryShuttleAccess(me, i)]);
      }
    } else {

      #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
      for (i32 i = 0; i < NW; ++i) {
        carry[i] = CSLOAD(&carryShuttlePtr[(gr - 1) * WIDTH + CarryShuttleAccess((me + G_W - 1) % G_W, i) /* ((me!=0) + NW - 1 + i) % NW*/]);
      }

      if (me == 0) {
        carry[NW] = carry[NW-1];
        for (i32 i = NW-1; i; --i) { carry[i] = carry[i-1]; }
        carry[0] = carry[NW];
      }
    }
  }

  // Apply each 32 or 64 bit carry to the 2 words.  Apply weights.
  F base = weights.y, baseHalf = base * 0.5f;              // Pre-halved: fancyMul(a/2, b) is exactly fancyMul(a, b) / 2
  if (NTT_WEIGHT_TABLE == 2) { OPAQUE(ntwIdx); }
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (i32 i = 0; i < NW; ++i) {
    u32 ntwE = 0;
    if (NTT_WEIGHT_TABLE) { ntwE = ntwLoad2(nttWeights, ntwIdx, i, ntwKept[i]); }
#if PFA
    combo_counter = pfaComboI(lowMe, i, line, 31, bigword_weight_shift_minus1, NTT_FWD_SHIFT(31));
#endif
    bool wrap = NTT_WEIGHT_TABLE ? (ntwE & NTW_WRAP) != 0 : frac_bits > base_frac_bits;
    bool wrap1 = NTT_WEIGHT_TABLE ? (ntwE & NTW_WRAP1) != 0 : frac_bits + FRAC_BPW_HI > FRAC_BPW_HI;
    F weight1 = i == 0 ? base : fancyMul(wrap ? baseHalf : base, fweightStep(i));
    F weight2 = optionalHalve(fancyMul(weight1, WEIGHT_STEP), wrap1);
#if PFA
    { F2 pw0, pw1; if (NTT_WEIGHT_TABLE) { pfaWeightsIW(lowMe, i, line, THREAD_WEIGHTS, wrap, wrap1, &pw0, &pw1); }
      else { pfaWeightsI(lowMe, i, line, THREAD_WEIGHTS, &pw0, &pw1); } weight1 = pw0.y; weight2 = pw1.y; }
#endif
    // Generate the second weight shift
    u32 weight_shift0 = weight_shift;
    combo_counter += combo_step;
    if (weight_shift > 31) weight_shift -= 31;
    u32 weight_shift1 = weight_shift;
    // Generate big-word/little-word flag, propagate final carry
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
    if (NTT_WEIGHT_TABLE) {
      weight_shift0 = ntwShr31(ntwE, 0); weight_shift1 = ntwShr31(ntwE, 1);
      biglit0 = ntwE & NTW_BIG0;
    }
    wu[i] = carryFinal(wu[i], carry[i], biglit0);
    // With FUSE_WEIGHT_BUTTERFLY the "high" half's weights are parked here and applied by FMA in the first butterfly below
    if (!FUSE_WEIGHT_BUTTERFLY || i < NW/2) uF2[i] = U2(weight1 * wu[i].x, weight2 * wu[i].y); else uF2[i] = U2(weight1, weight2);
    u31[i] = U2(shl(make_Z31(wu[i].x), weight_shift0), shl(make_Z31(wu[i].y), weight_shift1));

    // Generate weight shifts and frac_bits for next pair
    combo_counter += combo_bigstep;
    if (weight_shift > 31) weight_shift -= 31;
  }

  // To save a few F32 ops we do the first butterfly of the radix-4 or radix-8 step here using FMA to apply half of the weights (see FFT64 above).
  if (FUSE_WEIGHT_BUTTERFLY) {
    for (i32 i = 0; i < NW/2; ++i) {
      F2 weights = uF2[i + NW/2];                                   // The weights of the high half, parked in uF2 above
      uF2[i + NW/2] = U2((F) wu[i + NW/2].x, (F) wu[i + NW/2].y);   // The FFT values to apply the weights to are in wu.
      X2ad(uF2[i], uF2[i + NW/2], weights);                         // Compute uF2[i] +/- weights * uF2[i+NW/2]
    }
  }

  fft_WIDTH2(ldsF2, uF2, smallTrigF2, WMUL, lowMe);
  if (gr == H / WMUL) { waitLinesRead(ready); }
  writeCarryFusedLines(uF2, outF2, gr, me, line, lowMe);

  dependentLaunch();   // Next kernel will be fftMiddleInFP32

  fft_WIDTH2(lds31, u31, smallTrig31, WMUL, lowMe);
  writeCarryFusedLines(u31, out31, gr, me, line, lowMe);
}


/**************************************************************************/
/*    Similar to above, but for a hybrid FFT based on FP32 & GF(M61^2)    */
/**************************************************************************/

#elif FFT_TYPE == FFT3261

// The "carryFused" is equivalent to the sequence: fftW, carryA, carryB, fftPremul.
// It uses "stairway forwarding" (forwarding carry data from one workgroup to the next)
#if WAVEFRONT_R2
KERNEL_CAP(G_W * WMUL) carryFused(P(T2) out, CP(T2) in, P(i64) carryShuttle, P(u32) ready, Trig smallTrig,
#else
KERNEL_CAP(G_W * WMUL) carryFused(PA_CF(T2) out, CPA_CF(T2) in, P(i64) carryShuttle, P(u32) ready, Trig smallTrig,
#endif
                              ConstBigTabFP32 CONST_THREAD_WEIGHTS, BigTabFP32 THREAD_WEIGHTS, P(uint) bufROE) {
  local GF61 lds61[LDS_BYTES(WMUL) / sizeof(GF61)];
  local F2 *ldsF2 = (local F2 *) lds61;
  LDSinit(lds61, WMUL);

  F2 uF2[NW];
  GF61 u61[NW];

  u32 gr = get_group_id(0);
  u32 me = get_local_id(0);

  u32 H = BIG_HEIGHT;
#if WMUL == 1
  u32 lowMe = me;
  u32 line = gr;
#else
  u32 lowMe = me % G_W;           // lane-id in one of the WMUL sub-workgroups.
  u32 line = gr * WMUL + me / G_W;
#endif
  if (line >= H) line -= H;
#if WAVEFRONT_R2
#if PFA_CARRY_SEED
  const F2 encodedSeed = THREAD_WEIGHTS[WIDTH + BIG_HEIGHT + line * G_W + lowMe];
  const uint2 seed = U2(as_uint(encodedSeed.x), as_uint(encodedSeed.y));
#endif
#endif

  CP(F2) inF2 = (CP(F2)) in;
  P(F2) outF2 = (P(F2)) out;
  TrigFP32 smallTrigF2 = (TrigFP32) smallTrig;
  CP(GF61) in61 = (CP(GF61)) (in + DISTGF61);
  P(GF61) out61 = (P(GF61)) (out + DISTGF61);
  TrigGF61 smallTrig61 = (TrigGF61) (smallTrig + DISTWTRIGGF61);

  setPriority(3);

// Try this weird FFT_width call that adds a "hidden zero" when unrolling.  This prevents the compiler from finding
// common sub-expressions to re-use in the second fft_WIDTH call.  Re-using this data requires dozens of VGPRs
// which causes a terrible reduction in occupancy.
  u32 zerohack = ZEROHACK_W * (u32) get_group_id(0) / 131072;

#if WAVEFRONT_R2
  // Every programmatic graph predecessor may still be writing.
  // Wait before reading the first component, not just the last one.
  dependentLaunchWait();

#if CF_IN == 1
  readCarryFusedLine(in61, u61, line, lowMe);
  fft_WIDTH1(lds61 + zerohack, u61, smallTrig61 + zerohack, WMUL, lowMe);
  readCarryFusedLine(inF2, uF2, line, lowMe);
  fft_WIDTH1(ldsF2 + zerohack, uF2, smallTrigF2 + zerohack, WMUL, lowMe);
#elif CF_IN==6
  readCarryFusedLine(inF2, uF2, line, lowMe);
  readCarryFusedLine(in61, u61, line, lowMe);
  fft_WIDTH1(ldsF2 + zerohack, uF2, smallTrigF2 + zerohack, WMUL, lowMe);
  fft_WIDTH1(lds61 + zerohack, u61, smallTrig61 + zerohack, WMUL, lowMe);
#elif CF_IN==7
  readCarryFusedLine(in61, u61, line, lowMe);
  readCarryFusedLine(inF2, uF2, line, lowMe);
  fft_WIDTH1(lds61 + zerohack, u61, smallTrig61 + zerohack, WMUL, lowMe);
  fft_WIDTH1(ldsF2 + zerohack, uF2, smallTrigF2 + zerohack, WMUL, lowMe);
#else
  readCarryFusedLine(inF2, uF2, line, lowMe);
  fft_WIDTH1(ldsF2 + zerohack, uF2, smallTrigF2 + zerohack, WMUL, lowMe);
  readCarryFusedLine(in61, u61, line, lowMe);
  fft_WIDTH1(lds61 + zerohack, u61, smallTrig61 + zerohack, WMUL, lowMe);
#endif
#else
  dependentLaunchWait();   // Previous kernel was fftMiddleOutGF61

  readCarryFusedLines(inF2, uF2, gr, me, line, lowMe);
  fft_WIDTH1(ldsF2 + zerohack, uF2, smallTrigF2 + zerohack, WMUL, lowMe);

  readCarryFusedLines(in61, u61, gr, me, line, lowMe);
  fft_WIDTH1(lds61 + zerohack, u61, smallTrig61 + zerohack, WMUL, lowMe);
#endif

  Word2 wu[NW];
  u32 me_frac_bits = fracBits(lowMe * H * 2);
#if !NVIDIAGPU || CUDA_BACKEND
  F2 weights = fancyMul(TFLOAD(&THREAD_WEIGHTS[lowMe]), TSLOAD(&THREAD_WEIGHTS[G_W + line]));
  u32 line_frac_bits = fracBits(line * 2);
  u32 base_frac_bits = me_frac_bits + line_frac_bits;
  weights.x = optionalDouble(weights.x, base_frac_bits > line_frac_bits);
  weights.y = optionalHalve(weights.y, base_frac_bits > line_frac_bits);
#else
  F2 weights = fancyMul(TFLOAD(&THREAD_WEIGHTS[lowMe]), CONST_THREAD_WEIGHTS[line % 64]);
  u32 partialLine_frac_bits = fracBits((line % 64) * 2);
  u32 base_frac_bits = me_frac_bits + partialLine_frac_bits;
  weights.x = optionalDouble(weights.x, base_frac_bits > partialLine_frac_bits);
  weights.y = optionalHalve(weights.y, base_frac_bits > partialLine_frac_bits);
  weights = fancyMul(weights, CONST_THREAD_WEIGHTS[64 + line / 64]);
  partialLine_frac_bits = fracBits(((line / 64) * 64) * 2);
  base_frac_bits = base_frac_bits + partialLine_frac_bits;
  weights.x = optionalDouble(weights.x, base_frac_bits > partialLine_frac_bits);
  weights.y = optionalHalve(weights.y, base_frac_bits > partialLine_frac_bits);
#endif

  P(i64) carryShuttlePtr = (P(i64)) carryShuttle;
  i64 carry[NW+1];

  float roundMax = 0;
  float carryMax = 0;

  u32 word_index = (lowMe * H + line) * 2;

  // Weight is 2^[ceil(qj / n) - qj/n] where j is the word index, q is the Mersenne exponent, and n is the number of words.
  // Let s be the shift amount for word 1.  The shift amount for word x is ceil(x * (s - 1) + num_big_words_less_than_x) % 61.
  const u32 log2_root_two = LOG2_ROOT_TWO61;
  const u32 bigword_weight_shift = (NWORDS - EXP % NWORDS) * log2_root_two % 61;
#if WAVEFRONT_R2
  const u32 bigword_weight_shift_minus1 = (bigword_weight_shift + 60) % 61;
#else
  u32 bigword_weight_shift_minus1 = (bigword_weight_shift + 60) % 61;
  HIDE_ZERO(bigword_weight_shift_minus1);
#endif

  // Derive the big vs. little flags from the fractional number of bits in each word.
  // Create a 64-bit counter that tracks both weight shifts and frac_bits (adding 0xFFFFFFFF to effect the ceil operation required for weight shift).
  union { uint2 a; u64 b; } combo;
#define frac_bits       combo.a[0]
#define weight_shift    combo.a[1]
#define combo_counter   combo.b

  const u64 combo_step = make_u64(bigword_weight_shift_minus1, FRAC_BPW_HI);
#if WAVEFRONT_R2
  const u64 combo_bigstep = (comboFracBits(G_W * H * 2 - 1) + make_u64((G_W * H * 2 - 1) * bigword_weight_shift_minus1, 0)) % (61ULL << 32);
  combo_counter = comboFracBits(word_index) + make_u64(word_index * bigword_weight_shift_minus1, 0xFFFFFFFF);
  weight_shift = weight_shift % 61;
  u64 starting_combo_counter = combo_counter;     // Save starting counter before adding log2_NWORDS+1 for applying weights after carry propagation

  // We also adjust shift amount for the fact that NTT returns results multiplied by 2*NWORDS.
  const u32 log2_NWORDS = (WIDTH == 256 ? 8 : WIDTH == 512 ? 9 : WIDTH == 1024 ? 10 : WIDTH == 2048 ? 11 : 12) +
                          LOG2_MIDDLE_NTT +
                          (SMALL_HEIGHT == 256 ? 8 : SMALL_HEIGHT == 512 ? 9 : SMALL_HEIGHT == 1024 ? 10 : SMALL_HEIGHT == 2048 ? 11 : 12) + 1;
  weight_shift = weight_shift + log2_NWORDS + 1;
  if (weight_shift > 61) weight_shift -= 61;
#else
  const u64 combo_bigstep = (comboFracBits(G_W * H * 2 - 1) + make_u64((G_W * H * 2 - 1) * bigword_weight_shift_minus1, 0)) % ((u64) 61 << 32);
  combo_counter = comboFracBits(word_index) + make_u64(word_index * bigword_weight_shift_minus1 + NTT_INV_SHIFT(61), 0xFFFFFFFF);
  weight_shift = weight_shift % 61;
  // The first loop's shifts are k + NTT_INV_SHIFT, the second's k + NTT_FWD_SHIFT (see weight.cl)
#endif

  // Apply the inverse weights and carry propagate pairs to generate the output carries

  F invBase = weights.x, invBase2 = invBase + invBase;     // Pre-doubled: fancyMul(2a, b) is exactly 2 * fancyMul(a, b)
#if WAVEFRONT_R2
#if HYBRID_WEIGHT_TABLE
  HybridWtTab hpwTable = (HybridWtTab)(THREAD_WEIGHTS + WIDTH + BIG_HEIGHT);
  u32 hpwIdx = line * WIDTH + lowMe;
  u32 hpwKept[NW];
#endif
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (u32 i = 0; i < NW; ++i) {
#if HYBRID_WEIGHT_TABLE
    u32 packed = hpwKept[i] = hpwLoad1(hpwTable, hpwIdx, i);
    F2 pw0, pw1;
    pfaWeightsPacked(lowMe, i, line, THREAD_WEIGHTS, packed, &pw0, &pw1);
    F invWeight1 = pw0.x, invWeight2 = pw1.x;
    bool biglit0 = (packed & HPW_BIG0) != 0, biglit1 = (packed & HPW_BIG1) != 0;
    u32 weight_shift0 = hpwShr61(packed, 0), weight_shift1 = hpwShr61(packed, 1);
#else
#if PFA
#if PFA_CARRY_SEED
    combo_counter = pfaStoredCombo(seed, i, 61, bigword_weight_shift_minus1, log2_NWORDS + 1);
#else
    combo_counter = pfaComboI(lowMe, i, line, 61, bigword_weight_shift_minus1, log2_NWORDS + 1);
#endif
#endif
    // Generate the FP32 weights and second GF61 weight shift
    F invWeight1 = i == 0 ? invBase : fancyMul(frac_bits > base_frac_bits ? invBase2 : invBase, iweightStep(i));
    F invWeight2 = optionalDouble(fancyMul(invWeight1, IWEIGHT_STEP), frac_bits + FRAC_BPW_HI > FRAC_BPW_HI);
#if PFA
#if PFA_CARRY_SEED == 2
    { F2 pw0, pw1; pfaWeightsFromMask(lowMe, i, line, seed, THREAD_WEIGHTS, &pw0, &pw1); invWeight1 = pw0.x; invWeight2 = pw1.x; }
#elif PFA_CARRY_SEED
    { F2 pw0, pw1; pfaWeightsOf(lowMe + i * G_W, line % PFA_BH, pfaRowI(seed.y >> 11, i), THREAD_WEIGHTS, &pw0, &pw1); invWeight1 = pw0.x; invWeight2 = pw1.x; }
#else
    { F2 pw0, pw1; pfaWeightsI(lowMe, i, line, THREAD_WEIGHTS, &pw0, &pw1); invWeight1 = pw0.x; invWeight2 = pw1.x; }
#endif
#endif

    u32 weight_shift0 = weight_shift;
    combo_counter += combo_step;
    if (weight_shift > 61) weight_shift -= 61;
    u32 weight_shift1 = weight_shift;

    // Generate big-word/little-word flags
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
    bool biglit1 = frac_bits >= -FRAC_BPW_HI;   // Same as frac_bits + FRAC_BPW_HI <= FRAC_BPW_HI;

#endif
#else
  // With NTT_WEIGHT_TABLE the weight shifts and big-word flags come from the table (see weight.cl) and the counters go unused
  NttWtTab nttWeights = (NttWtTab) (THREAD_WEIGHTS + (PFA ? WIDTH : G_W) + BIG_HEIGHT);   // after the FP weights
  u32 ntwIdx = line * WIDTH + lowMe;
  u32 ntwKept[NW];
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (u32 i = 0; i < NW; ++i) {
    u32 ntwE = 0;
    if (NTT_WEIGHT_TABLE) { ntwE = ntwKept[i] = ntwLoad1(nttWeights, ntwIdx, i); }
#if PFA
    combo_counter = pfaComboI(lowMe, i, line, 61, bigword_weight_shift_minus1, NTT_INV_SHIFT(61));
#endif
    // Generate the FP32 weights and second GF61 weight shift
    bool wrap = NTT_WEIGHT_TABLE ? (ntwE & NTW_WRAP) != 0 : frac_bits > base_frac_bits;
    bool wrap1 = NTT_WEIGHT_TABLE ? (ntwE & NTW_WRAP1) != 0 : frac_bits + FRAC_BPW_HI > FRAC_BPW_HI;
    F invWeight1 = i == 0 ? invBase : fancyMul(wrap ? invBase2 : invBase, iweightStep(i));
    F invWeight2 = optionalDouble(fancyMul(invWeight1, IWEIGHT_STEP), wrap1);
#if PFA
    { F2 pw0, pw1; if (NTT_WEIGHT_TABLE) { pfaWeightsIW(lowMe, i, line, THREAD_WEIGHTS, wrap, wrap1, &pw0, &pw1); }
      else { pfaWeightsI(lowMe, i, line, THREAD_WEIGHTS, &pw0, &pw1); } invWeight1 = pw0.x; invWeight2 = pw1.x; }
#endif

    u32 weight_shift0 = weight_shift;
    combo_counter += combo_step;
    if (weight_shift > 61) weight_shift -= 61;
    u32 weight_shift1 = weight_shift;

    // Generate big-word/little-word flags
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
    bool biglit1 = frac_bits >= -FRAC_BPW_HI;   // Same as frac_bits + FRAC_BPW_HI <= FRAC_BPW_HI;
    if (NTT_WEIGHT_TABLE) {
      weight_shift0 = ntwShr61(ntwE, 0); weight_shift1 = ntwShr61(ntwE, 1);
      biglit0 = ntwE & NTW_BIG0; biglit1 = ntwE & NTW_BIG1;
    }

#endif
    // Apply the inverse weights, optionally compute roundoff error, and convert to integer.  Also apply MUL3 here.
    // Then propagate carries through two words (the first carry does not have to be accurately calculated because it will
    // be accurately calculated by carryFinal later on).  The second carry must be accurate for output to the carry shuttle.
    wu[i] = weightAndCarryPairSloppy(SWAP_XY(uF2[i]), SWAP_XY(u61[i]), invWeight1, invWeight2, weight_shift0, weight_shift1,
                      // For an LL test, add -2 as the very initial "carry in"
                      // We'd normally use logical &&, but the compiler whines with warning and bitwise fixes it
                      LL != 0, (LL & (i == 0) & (line==0) & (me == 0)) ? -2 : 0, biglit0, biglit1, &carry[i], &roundMax, &carryMax);

    // Generate weight shifts and frac_bits for next pair
    combo_counter += combo_bigstep;
    if (weight_shift > 61) weight_shift -= 61;
  }
#if WAVEFRONT_R2
  combo_counter = starting_combo_counter;     // Restore starting counter for applying weights after carry propagation
#else
  // Restart the counter for the second loop.  Recomputed rather than saved before the first:  4:512:8:512 carryFused on an RTX 5080
  // 121 us vs 129, and with NTT_WEIGHT_TABLE both loops start from the same counter, which the compiler then keeps live across the
  // FFT with all of the first loop's shifts and flags (253 us)
  combo_counter = comboFracBits(word_index) + make_u64(word_index * bigword_weight_shift_minus1 + NTT_FWD_SHIFT(61), 0xFFFFFFFF);
  weight_shift = weight_shift % 61;
#endif

  // Write out our carries for the last line in this group. Only groups 0 to H/WMUL-1 need to write carries out.
  // Group H/WMUL is a duplicate of group 0 (producing the same results) so we don't care about that group writing out,
  // but it's fine either way.
  // AMD's OpenCL Windows compiler generates warnings about always true if statements for WMUL-1.  So instead an #if is required
#if WMUL == 1
  if (gr < H) {
#else
  if (gr < H / WMUL && me >= (WMUL-1) * G_W) {
#endif
#if WAVEFRONT_R2
    csWaitSlotFree(ready, gr, lowMe);
    for (i32 i = 0; i < NW; ++i) { CSSTORE(&carryShuttlePtr[CS_SLOT(gr) * WIDTH + CarryShuttleAccess(lowMe, i)], carry[i]); }
#else
    for (i32 i = 0; i < NW; ++i) { CSSTORE(&carryShuttlePtr[gr * WIDTH + CarryShuttleAccess(lowMe, i)], carry[i]); }
#endif

    // Tell next group that its carries are ready
    csReleaseFence();
#if !OLD_FENCE
    sync();   // Make sure all lanes have completed the CSSTORE
    if (lowMe % READY_LANES == 0) {
#if WAVEFRONT_R2
      u32 pos = CS_SLOT(gr) * READY_PER_LINE + lowMe / READY_LANES;
      atomic_store((global atomic_uint *) &ready[pos], CS_FULL(gr));
#else
      u32 pos = gr * READY_PER_LINE + lowMe / READY_LANES;
      atomic_store((global atomic_uint *) &ready[pos], 1);
#endif
    }
#endif
  }

#if OLD_FENCE
  // Order the carry stores ahead of the ready flag.  This barrier must be reached by every work-item of the
  // workgroup: gr is uniform, but "me >= (WMUL-1) * G_W" is not, and a barrier under divergent control flow
  // is undefined.  No barrier is needed when a sub-workgroup is a single wavefront.
  if (gr < H / WMUL) {
    bar(G_W);
#if WMUL == 1
#if WAVEFRONT_R2
    if (lowMe == 0) { atomic_store((global atomic_uint *) &ready[CS_SLOT(gr)], CS_FULL(gr)); }
#else
    if (lowMe == 0) { atomic_store((global atomic_uint *) &ready[gr], 1); }
#endif
#else
#if WAVEFRONT_R2
    if (me >= (WMUL-1) * G_W && lowMe == 0) { atomic_store((global atomic_uint *) &ready[CS_SLOT(gr)], CS_FULL(gr)); }
#else
    if (me >= (WMUL-1) * G_W && lowMe == 0) { atomic_store((global atomic_uint *) &ready[gr], 1); }
#endif
#endif
  }
#endif

  // Group zero will be redone when gr == H / WMUL
  if (gr == 0) { signalLinesRead(ready); return; }

  // The redo of line 0 takes its carries from column x - 1 of the last line.  With PFA so do the other lines that are multiples of PFA_BH.
#if PFA
  bool rotatedCarries = pfaRotatedLine(gr * WMUL);
#else
  bool rotatedCarries = gr >= H / WMUL;
#endif

  // Do some work while our carries may not be ready
  setPriority(0);

#if ROE
  updateStats((local u32 *) lds61, G_W * WMUL, H / WMUL, bufROE, roundMax);
#elif STATS & (1 << MUL3)
  updateStats((local u32 *) lds61, G_W * WMUL, H / WMUL, bufROE, carryMax);
#endif

  // Shuffle carries up
  shufl_carries_up(lds61, carry, me, lowMe);

  // Wait until our carries are ready.  The barrier below must be reached by every work-item of the
  // workgroup, so the spin-wait and the barrier sit outside the "me < G_W" guard.
#if OLD_FENCE
#if WAVEFRONT_R2
  if (me == 0) { do { spin(); } while(CS_NOT_FULL(atomic_load_explicit((global atomic_uint *) &ready[CS_SLOT(gr - 1)], memory_order_relaxed, memory_scope_device), gr - 1)); }
#else
  if (me == 0) { do { spin(); } while(!atomic_load_explicit((global atomic_uint *) &ready[gr - 1], memory_order_relaxed, memory_scope_device)); }
#endif
  bar();
#endif
  if (me < G_W) {
#if OLD_FENCE
    csAcquireFence();
    // Clear carry ready flag for next iteration
#if WAVEFRONT_R2
    if (!CS_RING && me == 0) ready[gr - 1] = 0;     // CS_RING: freed after the carries are loaded
#else
    if (me == 0) ready[gr - 1] = 0;
#endif
#else
#if WAVEFRONT_R2
    u32 pos = CS_SLOT(gr - 1) * READY_PER_LINE + me / READY_LANES;
    if (me % READY_LANES == 0) {
      do { spin(); } while(CS_NOT_FULL(atomic_load_explicit((global atomic_uint *) &ready[pos], memory_order_relaxed, memory_scope_device), gr - 1));
#else
    u32 pos = (gr - 1) * READY_PER_LINE + me / READY_LANES;
    if (me % READY_LANES == 0) {
      do { spin(); } while(atomic_load_explicit((global atomic_uint *) &ready[pos], memory_order_relaxed, memory_scope_device) == 0);
#endif
    }
    sync();
    csAcquireFence();
    // Clear carry ready flag for next iteration
#if WAVEFRONT_R2
    if (!CS_RING && me % READY_LANES == 0) ready[(gr - 1) * READY_PER_LINE + me / READY_LANES] = 0;     // CS_RING: freed after the carries are loaded
#else
    if (me % READY_LANES == 0) ready[(gr - 1) * READY_PER_LINE + me / READY_LANES] = 0;
#endif
#endif
    setPriority(1);
  }

#if !OLD_FENCE
  // For the last group the carry reading is shifted, so the per-wavefront ready flags are not enough and a
  // barrier is needed.  gr is uniform but "me < G_W" is not, so the barrier is taken outside that guard and
  // the shuttle reads resume in a second "me < G_W" block.
  if (rotatedCarries) { bar(); }
#endif

  if (me < G_W) {

    // Read from the carryShuttle carries produced by the previous WIDTH group.  Rotate carries from the last WIDTH line.
    // The new carry layout lets the AMD compiler generate global_load_dwordx4 instructions.
    if (!rotatedCarries) {
      #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
      for (i32 i = 0; i < NW; ++i) {
#if WAVEFRONT_R2
        carry[i] = CSLOAD(&carryShuttlePtr[CS_SLOT(gr - 1) * WIDTH + CarryShuttleAccess(me, i)]);
#else
        carry[i] = CSLOAD(&carryShuttlePtr[(gr - 1) * WIDTH + CarryShuttleAccess(me, i)]);
#endif
      }
    } else {

      #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
      for (i32 i = 0; i < NW; ++i) {
#if WAVEFRONT_R2
        carry[i] = CSLOAD(&carryShuttlePtr[CS_SLOT(gr - 1) * WIDTH + CarryShuttleAccess((me + G_W - 1) % G_W, i) /* ((me!=0) + NW - 1 + i) % NW*/]);
#else
        carry[i] = CSLOAD(&carryShuttlePtr[(gr - 1) * WIDTH + CarryShuttleAccess((me + G_W - 1) % G_W, i) /* ((me!=0) + NW - 1 + i) % NW*/]);
#endif
      }

      if (me == 0) {
        carry[NW] = carry[NW-1];
        for (i32 i = NW-1; i; --i) { carry[i] = carry[i-1]; }
        carry[0] = carry[NW];
      }
    }
  }
#if WAVEFRONT_R2
  csFreeSlot(ready, gr, me, rotatedCarries);

  // Apply each 32 or 64 bit carry to the 2 words.  Apply weights.
  F base = weights.y, baseHalf = base * 0.5f;              // Pre-halved: fancyMul(a/2, b) is exactly fancyMul(a, b) / 2
#if HYBRID_WEIGHT_TABLE == 2
  OPAQUE(hpwIdx);
#endif
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (i32 i = 0; i < NW; ++i) {
#if HYBRID_WEIGHT_TABLE
    u32 packed = hpwLoad2(hpwTable, hpwIdx, i, hpwKept[i]);
    F2 pw0, pw1;
    pfaWeightsPacked(lowMe, i, line, THREAD_WEIGHTS, packed, &pw0, &pw1);
    F weight1 = pw0.y, weight2 = pw1.y;
    bool biglit0 = (packed & HPW_BIG0) != 0;
    u32 weight_shift0 = hpwShl61(packed, 0, log2_NWORDS + 1), weight_shift1 = hpwShl61(packed, 1, log2_NWORDS + 1);
#else
#if PFA
#if PFA_CARRY_SEED
    combo_counter = pfaStoredCombo(seed, i, 61, bigword_weight_shift_minus1, 0);
#else
    combo_counter = pfaComboI(lowMe, i, line, 61, bigword_weight_shift_minus1, 0);
#endif
#endif
    // Calculate inverse weights
    F weight1 = i == 0 ? base : fancyMul(frac_bits > base_frac_bits ? baseHalf : base, fweightStep(i));
    F weight2 = optionalHalve(fancyMul(weight1, WEIGHT_STEP), frac_bits + FRAC_BPW_HI > FRAC_BPW_HI);
#if PFA
#if PFA_CARRY_SEED == 2
    { F2 pw0, pw1; pfaWeightsFromMask(lowMe, i, line, seed, THREAD_WEIGHTS, &pw0, &pw1); weight1 = pw0.y; weight2 = pw1.y; }
#elif PFA_CARRY_SEED
    { F2 pw0, pw1; pfaWeightsOf(lowMe + i * G_W, line % PFA_BH, pfaRowI(seed.y >> 11, i), THREAD_WEIGHTS, &pw0, &pw1); weight1 = pw0.y; weight2 = pw1.y; }
#else
    { F2 pw0, pw1; pfaWeightsI(lowMe, i, line, THREAD_WEIGHTS, &pw0, &pw1); weight1 = pw0.y; weight2 = pw1.y; }
#endif
#endif
    // Generate the second weight shift
    u32 weight_shift0 = weight_shift;
    combo_counter += combo_step;
    if (weight_shift > 61) weight_shift -= 61;
    u32 weight_shift1 = weight_shift;
    // Generate big-word/little-word flag, propagate final carry
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
#endif
#else

  // Apply each 32 or 64 bit carry to the 2 words.  Apply weights.
  F base = weights.y, baseHalf = base * 0.5f;              // Pre-halved: fancyMul(a/2, b) is exactly fancyMul(a, b) / 2
  if (NTT_WEIGHT_TABLE == 2) { OPAQUE(ntwIdx); }
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (i32 i = 0; i < NW; ++i) {
    u32 ntwE = 0;
    if (NTT_WEIGHT_TABLE) { ntwE = ntwLoad2(nttWeights, ntwIdx, i, ntwKept[i]); }
#if PFA
    combo_counter = pfaComboI(lowMe, i, line, 61, bigword_weight_shift_minus1, NTT_FWD_SHIFT(61));
#endif
    // Calculate inverse weights
    bool wrap = NTT_WEIGHT_TABLE ? (ntwE & NTW_WRAP) != 0 : frac_bits > base_frac_bits;
    bool wrap1 = NTT_WEIGHT_TABLE ? (ntwE & NTW_WRAP1) != 0 : frac_bits + FRAC_BPW_HI > FRAC_BPW_HI;
    F weight1 = i == 0 ? base : fancyMul(wrap ? baseHalf : base, fweightStep(i));
    F weight2 = optionalHalve(fancyMul(weight1, WEIGHT_STEP), wrap1);
#if PFA
    { F2 pw0, pw1; if (NTT_WEIGHT_TABLE) { pfaWeightsIW(lowMe, i, line, THREAD_WEIGHTS, wrap, wrap1, &pw0, &pw1); }
      else { pfaWeightsI(lowMe, i, line, THREAD_WEIGHTS, &pw0, &pw1); } weight1 = pw0.y; weight2 = pw1.y; }
#endif
    // Generate the second weight shift
    u32 weight_shift0 = weight_shift;
    combo_counter += combo_step;
    if (weight_shift > 61) weight_shift -= 61;
    u32 weight_shift1 = weight_shift;
    // Generate big-word/little-word flag, propagate final carry
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
    if (NTT_WEIGHT_TABLE) {
      weight_shift0 = ntwShr61(ntwE, 0); weight_shift1 = ntwShr61(ntwE, 1);
      biglit0 = ntwE & NTW_BIG0;
    }
#endif
    wu[i] = carryFinal(wu[i], carry[i], biglit0);
    // With FUSE_WEIGHT_BUTTERFLY the "high" half's weights are parked here and applied by FMA in the first butterfly below
    if (!FUSE_WEIGHT_BUTTERFLY || i < NW/2) uF2[i] = U2(weight1 * wu[i].x, weight2 * wu[i].y); else uF2[i] = U2(weight1, weight2);
    u61[i] = U2(shl(make_Z61(wu[i].x), weight_shift0), shl(make_Z61(wu[i].y), weight_shift1));

    // Generate weight shifts and frac_bits for next pair
    combo_counter += combo_bigstep;
    if (weight_shift > 61) weight_shift -= 61;
  }

  // To save a few F32 ops we do the first butterfly of the radix-4 or radix-8 step here using FMA to apply half of the weights (see FFT64 above).
  if (FUSE_WEIGHT_BUTTERFLY) {
    for (i32 i = 0; i < NW/2; ++i) {
      F2 weights = uF2[i + NW/2];                                   // The weights of the high half, parked in uF2 above
      uF2[i + NW/2] = U2((F) wu[i + NW/2].x, (F) wu[i + NW/2].y);   // The FFT values to apply the weights to are in wu.
      X2ad(uF2[i], uF2[i + NW/2], weights);                         // Compute uF2[i] +/- weights * uF2[i+NW/2]
    }
  }

#if WAVEFRONT_R2
#if CF_OUT == 1
  fft_WIDTH2(lds61, u61, smallTrig61, WMUL, lowMe);
  if (gr == H / WMUL) { waitLinesRead(ready); }
  writeCarryFusedLine(u61, out61, line, lowMe);
  fft_WIDTH2(ldsF2, uF2, smallTrigF2, WMUL, lowMe);
  writeCarryFusedLine(uF2, outF2, line, lowMe);
  dependentLaunch();   // Next kernel will be fftMiddleInFP32
#else
  fft_WIDTH2(ldsF2, uF2, smallTrigF2, WMUL, lowMe);
  if (gr == H / WMUL) { waitLinesRead(ready); }
  writeCarryFusedLine(uF2, outF2, line, lowMe);
  dependentLaunch();   // Next kernel will be fftMiddleInFP32
  fft_WIDTH2(lds61, u61, smallTrig61, WMUL, lowMe);
  writeCarryFusedLine(u61, out61, line, lowMe);
#endif
#else
  fft_WIDTH2(ldsF2, uF2, smallTrigF2, WMUL, lowMe);
  if (gr == H / WMUL) { waitLinesRead(ready); }
  writeCarryFusedLines(uF2, outF2, gr, me, line, lowMe);

  dependentLaunch();   // Next kernel will be fftMiddleInFP32

  fft_WIDTH2(lds61, u61, smallTrig61, WMUL, lowMe);
  writeCarryFusedLines(u61, out61, gr, me, line, lowMe);
#endif
}


/**************************************************************************/
/*    Similar to above, but for an NTT based on GF(M31^2)*GF(M61^2)       */
/**************************************************************************/

#elif FFT_TYPE == FFT3161

// The "carryFused" is equivalent to the sequence: fftW, carryA, carryB, fftPremul.
// It uses "stairway forwarding" (forwarding carry data from one workgroup to the next)
KERNEL_CAP(G_W * WMUL) carryFused(PA_CF(T2) out, CPA_CF(T2) in, P(i64) carryShuttle, P(u32) ready, Trig smallTrig, P(uint) bufROE,
                                  NttWtTab nttWeights) {
  local GF61 lds61[LDS_BYTES(WMUL) / sizeof(GF61)];
  local GF31 *lds31 = (local GF31 *) lds61;
  LDSinit(lds61, WMUL);

  GF31 u31[NW];
  GF61 u61[NW];

  u32 gr = get_group_id(0);
  u32 me = get_local_id(0);

  u32 H = BIG_HEIGHT;
#if WMUL == 1
  u32 lowMe = me;
  u32 line = gr;
#else
  u32 lowMe = me % G_W;           // lane-id in one of the WMUL sub-workgroups.
  u32 line = gr * WMUL + me / G_W;
#endif
  if (line >= H) line -= H;

  CP(GF31) in31 = (CP(GF31)) (in + DISTGF31);
  P(GF31) out31 = (P(GF31)) (out + DISTGF31);
  TrigGF31 smallTrig31 = (TrigGF31) (smallTrig + DISTWTRIGGF31);
  CP(GF61) in61 = (CP(GF61)) (in + DISTGF61);
  P(GF61) out61 = (P(GF61)) (out + DISTGF61);
  TrigGF61 smallTrig61 = (TrigGF61) (smallTrig + DISTWTRIGGF61);

  setPriority(3);

// Try this weird FFT_width call that adds a "hidden zero" when unrolling.  This prevents the compiler from finding
// common sub-expressions to re-use in the second fft_WIDTH call.  Re-using this data requires dozens of VGPRs
// which causes a terrible reduction in occupancy.
  u32 zerohack = ZEROHACK_W * (u32) get_group_id(0) / 131072;

  dependentLaunchWait();   // Previous kernel was fftMiddleOutGF61

  readCarryFusedLines(in31, u31, gr, me, line, lowMe);
  fft_WIDTH1(lds31 + zerohack, u31, smallTrig31 + zerohack, WMUL, lowMe);

  readCarryFusedLines(in61, u61, gr, me, line, lowMe);
  fft_WIDTH1(lds61 + zerohack, u61, smallTrig61 + zerohack, WMUL, lowMe);

  Word2 wu[NW];

  P(i64) carryShuttlePtr = (P(i64)) carryShuttle;
  i64 carry[NW+1];

  u32 roundMax = 0;
  float carryMax = 0;

  u32 word_index = (lowMe * H + line) * 2;

  // Weight is 2^[ceil(qj / n) - qj/n] where j is the word index, q is the Mersenne exponent, and n is the number of words.
  // Let s be the shift amount for word 1.  The shift amount for word x is ceil(x * (s - 1) + num_big_words_less_than_x) % 31.
  const u32 m31_log2_root_two = LOG2_ROOT_TWO31;
  const u32 m31_bigword_weight_shift = (NWORDS - EXP % NWORDS) * m31_log2_root_two % 31;
  const u32 m31_bigword_weight_shift_minus1 = (m31_bigword_weight_shift + 30) % 31;
  const u32 m61_log2_root_two = LOG2_ROOT_TWO61;
  const u32 m61_bigword_weight_shift = (NWORDS - EXP % NWORDS) * m61_log2_root_two % 61;
  u32 m61_bigword_weight_shift_minus1 = (m61_bigword_weight_shift + 60) % 61;
  HIDE_ZERO(m61_bigword_weight_shift_minus1);

  // Derive the big vs. little flags from the fractional number of bits in each word.
  // Create a 64-bit counter that tracks both weight shifts and frac_bits (adding 0xFFFFFFFF to effect the ceil operation required for weight shift).
  union { uint2 a; u64 b; } m31_combo, m61_combo;
#define frac_bits           m31_combo.a[0]
#define m31_weight_shift    m31_combo.a[1]
#define m31_combo_counter   m31_combo.b
#define m61_weight_shift    m61_combo.a[1]
#define m61_combo_counter   m61_combo.b

  const u64 m31_combo_step = make_u64(m31_bigword_weight_shift_minus1, FRAC_BPW_HI);
  const u64 m31_combo_bigstep = (comboFracBits(G_W * H * 2 - 1) + make_u64((G_W * H * 2 - 1) * m31_bigword_weight_shift_minus1, 0)) % ((u64) 31 << 32);
  m31_combo_counter = comboFracBits(word_index) + make_u64(word_index * m31_bigword_weight_shift_minus1 + NTT_INV_SHIFT(31), 0xFFFFFFFF);
  m31_weight_shift = m31_weight_shift % 31;
  // The first loop's shifts are k + NTT_INV_SHIFT, the second's k + NTT_FWD_SHIFT (see weight.cl)
  const u64 m61_combo_step = make_u64(m61_bigword_weight_shift_minus1, FRAC_BPW_HI);
  const u64 m61_combo_bigstep = (comboFracBits(G_W * H * 2 - 1) + make_u64((G_W * H * 2 - 1) * m61_bigword_weight_shift_minus1, 0)) % ((u64) 61 << 32);
  m61_combo_counter = comboFracBits(word_index) + make_u64(word_index * m61_bigword_weight_shift_minus1 + NTT_INV_SHIFT(61), 0xFFFFFFFF);
  m61_weight_shift = m61_weight_shift % 61;

  // With NTT_WEIGHT_TABLE the weight shifts and big-word flags come from the table (see weight.cl) and the counters go unused
  u32 ntwIdx = line * WIDTH + lowMe;
  u32 ntwKept[NW];

  // Apply the inverse weights and carry propagate pairs to generate the output carries

  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (u32 i = 0; i < NW; ++i) {
#if PFA
    m31_combo_counter = pfaComboI(lowMe, i, line, 31, m31_bigword_weight_shift_minus1, NTT_INV_SHIFT(31));
    m61_combo_counter = pfaComboI(lowMe, i, line, 61, m61_bigword_weight_shift_minus1, NTT_INV_SHIFT(61));
#endif
    // Generate the second weight shifts
    u32 m31_weight_shift0 = m31_weight_shift;
    u32 m61_weight_shift0 = m61_weight_shift;
    CF_HI32_STEP(m31_combo_step, m61_combo_step);
    u32 m31_weight_shift1 = m31_weight_shift;
    u32 m61_weight_shift1 = m61_weight_shift;

    // Generate big-word/little-word flags
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
    bool biglit1 = frac_bits >= -FRAC_BPW_HI;   // Same as frac_bits + FRAC_BPW_HI <= FRAC_BPW_HI;

    if (NTT_WEIGHT_TABLE) {
      u32 e = ntwKept[i] = ntwLoad1(nttWeights, ntwIdx, i);
      m31_weight_shift0 = ntwShr31(e, 0); m31_weight_shift1 = ntwShr31(e, 1);
      m61_weight_shift0 = ntwShr61(e, 0); m61_weight_shift1 = ntwShr61(e, 1);
      biglit0 = e & NTW_BIG0; biglit1 = e & NTW_BIG1;
    }

    // Apply the inverse weights, optionally compute roundoff error, and convert to integer.  Also apply MUL3 here.
    // Then propagate carries through two words (the first carry does not have to be accurately calculated because it will
    // be accurately calculated by carryFinal later on).  The second carry must be accurate for output to the carry shuttle.
    wu[i] = weightAndCarryPairSloppy(SWAP_XY(u31[i]), SWAP_XY(u61[i]), m31_weight_shift0, m31_weight_shift1, m61_weight_shift0, m61_weight_shift1,
                      // For an LL test, add -2 as the very initial "carry in"
                      // We'd normally use logical &&, but the compiler whines with warning and bitwise fixes it
                      LL != 0, (LL & (i == 0) & (line==0) & (me == 0)) ? -2 : 0, biglit0, biglit1, &carry[i], &roundMax, &carryMax);

    // Generate weight shifts and frac_bits for next pair
    CF_HI32_STEP(m31_combo_bigstep, m61_combo_bigstep);
  }
  // Restart the counters for the second loop, recomputed (see the GF31 kernels)
  m31_combo_counter = comboFracBits(word_index) + make_u64(word_index * m31_bigword_weight_shift_minus1 + NTT_FWD_SHIFT(31), 0xFFFFFFFF);
  m31_weight_shift = m31_weight_shift % 31;
  m61_combo_counter = comboFracBits(word_index) + make_u64(word_index * m61_bigword_weight_shift_minus1 + NTT_FWD_SHIFT(61), 0xFFFFFFFF);
  m61_weight_shift = m61_weight_shift % 61;

  // Write out our carries for the last line in this group. Only groups 0 to H/WMUL-1 need to write carries out.
  // Group H/WMUL is a duplicate of group 0 (producing the same results) so we don't care about that group writing out,
  // but it's fine either way.
  // AMD's OpenCL Windows compiler generates warnings about always true if statements for WMUL-1.  So instead an #if is required
#if WMUL == 1
  if (gr < H) {
#else
  if (gr < H / WMUL && me >= (WMUL-1) * G_W) {
#endif
    for (i32 i = 0; i < NW; ++i) { CSSTORE(&carryShuttlePtr[gr * WIDTH + CarryShuttleAccess(lowMe, i)], carry[i]); }

    // Tell next group that its carries are ready
    csReleaseFence();
#if !OLD_FENCE
    sync();   // Make sure all lanes have completed the CSSTORE
    if (lowMe % READY_LANES == 0) {
      u32 pos = gr * READY_PER_LINE + lowMe / READY_LANES;
      atomic_store((global atomic_uint *) &ready[pos], 1);
    }
#endif
  }

#if OLD_FENCE
  // Order the carry stores ahead of the ready flag.  This barrier must be reached by every work-item of the
  // workgroup: gr is uniform, but "me >= (WMUL-1) * G_W" is not, and a barrier under divergent control flow
  // is undefined.  No barrier is needed when a sub-workgroup is a single wavefront.
  if (gr < H / WMUL) {
    bar(G_W);
#if WMUL == 1
    if (lowMe == 0) { atomic_store((global atomic_uint *) &ready[gr], 1); }
#else
    if (me >= (WMUL-1) * G_W && lowMe == 0) { atomic_store((global atomic_uint *) &ready[gr], 1); }
#endif
  }
#endif

  // Group zero will be redone when gr == H / WMUL
  if (gr == 0) { signalLinesRead(ready); return; }

  // The redo of line 0 takes its carries from column x - 1 of the last line.  With PFA so do the other lines that are multiples of PFA_BH.
#if PFA
  bool rotatedCarries = pfaRotatedLine(gr * WMUL);
#else
  bool rotatedCarries = gr >= H / WMUL;
#endif

  // Do some work while our carries may not be ready
  setPriority(0);

#if ROE
  float fltRoundMax = (float) roundMax / (float) 0x1FFFFFFF;      // For speed, roundoff was computed as 32-bit integer.  Convert to float - divide by M61.
  updateStats((local u32 *) lds61, G_W * WMUL, H / WMUL, bufROE, fltRoundMax);
#elif STATS & (1 << MUL3)
  updateStats((local u32 *) lds61, G_W * WMUL, H / WMUL, bufROE, carryMax);
#endif

  // Shuffle carries up
  shufl_carries_up(lds61, carry, me, lowMe);

  // Wait until our carries are ready.  The barrier below must be reached by every work-item of the
  // workgroup, so the spin-wait and the barrier sit outside the "me < G_W" guard.
#if OLD_FENCE
  if (me == 0) { do { spin(); } while(!atomic_load_explicit((global atomic_uint *) &ready[gr - 1], memory_order_relaxed, memory_scope_device)); }
  bar();
#endif
  if (me < G_W) {
#if OLD_FENCE
    csAcquireFence();
    // Clear carry ready flag for next iteration
    if (me == 0) ready[gr - 1] = 0;
#else
    u32 pos = (gr - 1) * READY_PER_LINE + me / READY_LANES;
    if (me % READY_LANES == 0) {
      do { spin(); } while(atomic_load_explicit((global atomic_uint *) &ready[pos], memory_order_relaxed, memory_scope_device) == 0);
    }
    sync();
    csAcquireFence();
    // Clear carry ready flag for next iteration
    if (me % READY_LANES == 0) ready[(gr - 1) * READY_PER_LINE + me / READY_LANES] = 0;
#endif
    setPriority(1);
  }

#if !OLD_FENCE
  // For the last group the carry reading is shifted, so the per-wavefront ready flags are not enough and a
  // barrier is needed.  gr is uniform but "me < G_W" is not, so the barrier is taken outside that guard and
  // the shuttle reads resume in a second "me < G_W" block.
  if (rotatedCarries) { bar(); }
#endif

  if (me < G_W) {

    // Read from the carryShuttle carries produced by the previous WIDTH group.  Rotate carries from the last WIDTH line.
    // The new carry layout lets the AMD compiler generate global_load_dwordx4 instructions.
    if (!rotatedCarries) {
      #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
      for (i32 i = 0; i < NW; ++i) {
        carry[i] = CSLOAD(&carryShuttlePtr[(gr - 1) * WIDTH + CarryShuttleAccess(me, i)]);
      }
    } else {

      #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
      for (i32 i = 0; i < NW; ++i) {
        carry[i] = CSLOAD(&carryShuttlePtr[(gr - 1) * WIDTH + CarryShuttleAccess((me + G_W - 1) % G_W, i) /* ((me!=0) + NW - 1 + i) % NW*/]);
      }

      if (me == 0) {
        carry[NW] = carry[NW-1];
        for (i32 i = NW-1; i; --i) { carry[i] = carry[i-1]; }
        carry[0] = carry[NW];
      }
    }
  }

  // Apply each 32 or 64 bit carry to the 2 words.  Apply weights.
  if (NTT_WEIGHT_TABLE == 2) { OPAQUE(ntwIdx); }
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (i32 i = 0; i < NW; ++i) {
#if PFA
    m31_combo_counter = pfaComboI(lowMe, i, line, 31, m31_bigword_weight_shift_minus1, NTT_FWD_SHIFT(31));
    m61_combo_counter = pfaComboI(lowMe, i, line, 61, m61_bigword_weight_shift_minus1, NTT_FWD_SHIFT(61));
#endif
    // Generate the second weight shifts
    u32 m31_weight_shift0 = m31_weight_shift;
    u32 m61_weight_shift0 = m61_weight_shift;
    CF_HI32_STEP(m31_combo_step, m61_combo_step);
    u32 m31_weight_shift1 = m31_weight_shift;
    u32 m61_weight_shift1 = m61_weight_shift;
    // Generate big-word/little-word flag, propagate final carry
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
    if (NTT_WEIGHT_TABLE) {
      u32 e = ntwLoad2(nttWeights, ntwIdx, i, ntwKept[i]);
      m31_weight_shift0 = ntwShr31(e, 0); m31_weight_shift1 = ntwShr31(e, 1);
      m61_weight_shift0 = ntwShr61(e, 0); m61_weight_shift1 = ntwShr61(e, 1);
      biglit0 = e & NTW_BIG0;
    }
    wu[i] = carryFinal(wu[i], carry[i], biglit0);
    u31[i] = U2(shl(make_Z31(wu[i].x), m31_weight_shift0), shl(make_Z31(wu[i].y), m31_weight_shift1));
    u61[i] = U2(shl(make_Z61(wu[i].x), m61_weight_shift0), shl(make_Z61(wu[i].y), m61_weight_shift1));

    // Generate weight shifts and frac_bits for next pair
    CF_HI32_STEP(m31_combo_bigstep, m61_combo_bigstep);
  }

  fft_WIDTH2(lds31, u31, smallTrig31, WMUL, lowMe);
  if (gr == H / WMUL) { waitLinesRead(ready); }
  writeCarryFusedLines(u31, out31, gr, me, line, lowMe);

  dependentLaunch();   // Next kernel will be fftMiddleInGF31

  fft_WIDTH2(lds61, u61, smallTrig61, WMUL, lowMe);
  writeCarryFusedLines(u61, out61, gr, me, line, lowMe);
}


/******************************************************************************/
/*  Similar to above, but for a hybrid FFT based on FP32*GF(M31^2)*GF(M61^2)  */
/******************************************************************************/

#elif FFT_TYPE == FFT323161

// The "carryFused" is equivalent to the sequence: fftW, carryA, carryB, fftPremul.
// It uses "stairway forwarding" (forwarding carry data from one workgroup to the next)
#if WAVEFRONT_R2

#if QR25
#if NWORDS!=3145728 || !CARRY64 || CARRY96 || !H7_CRT || FASTFP_SCALE!=61 || HYBRID_WEIGHT_TABLE!=3 || PFA!=3 || !AXIS_WEIGHT || LL || MUL3
#error Unsupported dual carry shape
#endif
#define DU_OFF 393216
DUAL_FN GF31 qrescale(TrigGF31 t,u32 x,u32 line,u32 packed,bool forward) {
  const GF31 w=TFLOAD(&t[DU_OFF+(forward?0:1536)+(line%3)*512+x]);
  const u32 wrap=(packed>>21)&1u, big=(packed>>10)&1u;
  const u32 k=forward?(1u-wrap):wrap;
  const u32 j=forward?k+big:k+1u-big;
  return U2(w.x<<k,w.y<<j);
}
template<int Q> DUAL_FN int qdigit(i64 v,int coef) {
  return rdq<Q>((long long)rdq<Q>(v)*coef);
}
DUAL_FN GF31 qform(i64 x,i64 y,GF31 w) {
  const int2 a=qpick<DQ0>(w);
  return qpack(make_int2(qdigit<DQ0>(x,a.x),qdigit<DQ0>(y,a.y)));
}
DUAL_FN GF31 qformFull(TrigGF31 t,u32 x,u32 line,u32 packed,i64 a,i64 b) {
  return qform(a,b,qrescale(t,x,line,packed,true));
}
// r is one representative of X mod P. s=R*2N*f*X mod Q.
// coef=(2N*f*P)^-1. 17212087=-R^2/P mod Q.
// The sum gives t=(X-r)/P mod Q after one Montgomery reduction.
DUAL_FN int qlift(int s,int coef,i64 r) {
  const u64 lo=(u64)(u32)r*18000834u;
  const u64 hi=(u64)(u32)((u64)r>>32)*17212087u;
  return rdq<DQ0>((long long)(lo+hi)+(long long)s*coef);
}
DUAL_FN H7Parts qcoefficient(int s,int coef,Z61 z,u32 shift,F x,F weight,float *maxROE) {
  const u64 r=shr(z,shift);
  const i32 t=qlift(s,coef,(i64)r);
  const float d=fma(x,weight,-(float)t);
  const float fact=1.f/(float)DQ0;
  const float nearest=fma(d,fact,RNDVAL);
  const i32 n=RNDVALfloatToInt(nearest);
  const i64 q=(i64)n*DQ0+t;
  *maxROE=max(*maxROE,fabs(fma(d,fact,RNDVAL-nearest)));
  H7Parts y={r,q};
  return y;
}

// RNDVALfloatToInt sign-extends 22 bits, |lift| <= 2^31.
// Thus |q| <= Q*2^21 + 2^31 and even |q|*2^15 + 2^61 +
// |q| + 2^20 fits i64. Work on signed limbs without splitting
// the high three bits and absorb the first spill after the wait.
DUAL_FN i32 qspill(i32 h,i32 low,u32 n) {
  return (h-low)>>(n-32);
}
DUAL_FN i64 qshift(i64 q,u32 n) {
  const u64 w=(u64)q<<14;
  return (i64)(n==47?w:w+w);
}
DUAL_FN Word2 qfinish(Word2 v,i64 carry,bool big) {
  const i64 a=v.x+carry;
  const u32 n=bitlen(big);
  const i32 h=hi32(a),b=lowBits(h,n-32);
  return make_Word2(as_long((int2)(lo32(a),b)),v.y+qspill(h,b,n));
}
DUAL_FN Word2 qrecover(F2 f,GF31 m,GF61 z,GF31 mul,F ix,F iy,u32 k,u32 l,bool b1,bool b2,i64* outCarry,float* roe,float* cmax) {
  const int2 r=qpick<DQ0>(m),s=qpick<DQ0>(mul);
  const H7Parts v=qcoefficient(r.y,s.x,z.y,k,f.y,ix,roe);
  const H7Parts w=qcoefficient(r.x,s.y,z.x,l,f.x,iy,roe);
  const u32 n=bitlen(b1), d=bitlen(b2);
  const i64 lo0=(i64)v.r-v.q;
  const i64 a=lo0;
  const i64 midCarry=qshift(v.q,n);
  const i64 lo1=(i64)w.r-w.q+midCarry;
  const i32 h=hi32(lo1), whi=lowBits(h,d-32);
  const i64 b=as_long((int2)(lo32(lo1),whi));
  *outCarry=qshift(w.q,d)+qspill(h,whi,d);
  *cmax=max(*cmax,max(boundCarry(midCarry),boundCarry(*outCarry)));
  return make_Word2(a,b);
}
#if QR25_CONVERT
// Use the unmodified M61 transform to recover the exact carried digits.
// Rebuild the other channel to enter or leave our private representation.
KERNEL_CAP(G_W*WMUL) dualConvert(P(T2) buf,u32 into,Trig baseTab,BigTabFP32 weightsQ,TrigGF31 dualTab) {
  local GF61 lds[LDS_BYTES(WMUL)/sizeof(GF61)];
  LDSinit(lds,WMUL);
  local GF31* lds31=(local GF31*)lds;
  const u32 me=get_local_id(0),t=me%64,line=get_group_id(0)*WMUL+me/64;
  P(GF61) data=(P(GF61))(buf+DISTGF61);
  TrigGF61 old=(TrigGF61)(baseTab+DISTWTRIGGF61);
  HybridWtTab tab=(HybridWtTab)(weightsQ+WIDTH+BIG_HEIGHT);
  GF61 u[8];
  GF31 v[8];
  readCarryFusedLine(data,u,line,t);
#pragma unroll
  for(int i=0;i<8;++i)u[i]=SWAP_XY(u[i]);
  fft_WIDTH1(lds,u,old,WMUL,t);
#pragma unroll
  for(int i=0;i<8;++i) {
    const u32 x=t+i*64,idx=line*512+x,packed=tab[idx];
    const u32 s=(hpwShr61(packed,0)+49)%61,d=(hpwShr61(packed,1)+49)%61;
    const i64 a=get_balanced_Z61(shr(u[i].y,s)),b=get_balanced_Z61(shr(u[i].x,d));
    if(into)v[i]=qformFull(dualTab,x,line,packed,a,b);
    else {
      const u32 fw=tab[1572864+idx];
      v[i]=U2(shr(make_Z31(a),hpwShr31(fw,0)),shr(make_Z31(b),hpwShr31(fw,1)));
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if(into)qFFT(lds31,v,dualTab,WMUL,t);
  else fft_WIDTH2(lds31,v,(TrigGF31)(baseTab+DISTWTRIGGF31),WMUL,t);
  writeCarryFusedLine(v,(P(GF31))(buf+DISTGF31),line,t);
}
#endif
#endif

KERNEL_CAP(G_W * WMUL) carryFused(P(T2) out, CP(T2) in, P(i64) carryShuttle, P(u32) ready, Trig smallTrig,
                              ConstBigTabFP32 CONST_THREAD_WEIGHTS, BigTabFP32 THREAD_WEIGHTS, P(uint) bufROE
#if QR25
    ,TrigGF31 dualTab
#endif
  ) {
#else
KERNEL_CAP(G_W * WMUL) carryFused(PA_CF(T2) out, CPA_CF(T2) in, P(i64) carryShuttle, P(u32) ready, Trig smallTrig,
                              ConstBigTabFP32 CONST_THREAD_WEIGHTS, BigTabFP32 THREAD_WEIGHTS, P(uint) bufROE) {
#endif
  local GF61 lds61[LDS_BYTES(WMUL) / sizeof(GF61)];
  local F2 *ldsF2 = (local F2 *) lds61;
  local GF31 *lds31 = (local GF31 *) lds61;
  LDSinit(lds61, WMUL);

  F2 uF2[NW];
  GF31 u31[NW];
  GF61 u61[NW];

  u32 gr = get_group_id(0);
  u32 me = get_local_id(0);

  u32 H = BIG_HEIGHT;
#if WMUL == 1
  u32 lowMe = me;
  u32 line = gr;
#else
  u32 lowMe = me % G_W;           // lane-id in one of the WMUL sub-workgroups.
  u32 line = gr * WMUL + me / G_W;
#endif
  if (line >= H) line -= H;
#if WAVEFRONT_R2
#if PFA_CARRY_SEED
  const F2 encodedSeed = THREAD_WEIGHTS[WIDTH + BIG_HEIGHT + line * G_W + lowMe];
  const uint2 seed = U2(as_uint(encodedSeed.x), as_uint(encodedSeed.y));
#endif
#endif

  CP(F2) inF2 = (CP(F2)) in;
  P(F2) outF2 = (P(F2)) out;
  TrigFP32 smallTrigF2 = (TrigFP32) smallTrig;
  CP(GF31) in31 = (CP(GF31)) (in + DISTGF31);
  P(GF31) out31 = (P(GF31)) (out + DISTGF31);
  TrigGF31 smallTrig31 = (TrigGF31) (smallTrig + DISTWTRIGGF31);
  CP(GF61) in61 = (CP(GF61)) (in + DISTGF61);
  P(GF61) out61 = (P(GF61)) (out + DISTGF61);
  TrigGF61 smallTrig61 = (TrigGF61) (smallTrig + DISTWTRIGGF61);

  setPriority(3);

// Try this weird FFT_width call that adds a "hidden zero" when unrolling.  This prevents the compiler from finding
// common sub-expressions to re-use in the second fft_WIDTH call.  Re-using this data requires dozens of VGPRs
// which causes a terrible reduction in occupancy.
  u32 zerohack = ZEROHACK_W * (u32) get_group_id(0) / 131072;

#if WAVEFRONT_R2
  // Every programmatic graph predecessor may still be writing.
  // Wait before reading the first component, not just the last one.
  dependentLaunchWait();

#if CF_IN == 1
  readCarryFusedLine(inF2, uF2, line, lowMe);
  fft_WIDTH1(ldsF2 + zerohack, uF2, smallTrigF2 + zerohack, WMUL, lowMe);
  readCarryFusedLine(in61, u61, line, lowMe);
  fft_WIDTH1(lds61 + zerohack, u61, smallTrig61 + zerohack, WMUL, lowMe);
  readCarryFusedLine(in31, u31, line, lowMe);
#if QR25
  qFFT(lds31,u31,dualTab,WMUL,lowMe);
#else
  fft_WIDTH1(lds31 + zerohack, u31, smallTrig31 + zerohack, WMUL, lowMe);
#endif
#elif CF_IN == 2
  readCarryFusedLine(in31, u31, line, lowMe);
#if QR25
  qFFT(lds31,u31,dualTab,WMUL,lowMe);
#else
  fft_WIDTH1(lds31 + zerohack, u31, smallTrig31 + zerohack, WMUL, lowMe);
#endif
  readCarryFusedLine(inF2, uF2, line, lowMe);
  fft_WIDTH1(ldsF2 + zerohack, uF2, smallTrigF2 + zerohack, WMUL, lowMe);
  readCarryFusedLine(in61, u61, line, lowMe);
  fft_WIDTH1(lds61 + zerohack, u61, smallTrig61 + zerohack, WMUL, lowMe);
#elif CF_IN == 3
  readCarryFusedLine(in31, u31, line, lowMe);
#if QR25
  qFFT(lds31,u31,dualTab,WMUL,lowMe);
#else
  fft_WIDTH1(lds31 + zerohack, u31, smallTrig31 + zerohack, WMUL, lowMe);
#endif
  readCarryFusedLine(in61, u61, line, lowMe);
  fft_WIDTH1(lds61 + zerohack, u61, smallTrig61 + zerohack, WMUL, lowMe);
  readCarryFusedLine(inF2, uF2, line, lowMe);
  fft_WIDTH1(ldsF2 + zerohack, uF2, smallTrigF2 + zerohack, WMUL, lowMe);
#elif CF_IN == 4
  readCarryFusedLine(in61, u61, line, lowMe);
  fft_WIDTH1(lds61 + zerohack, u61, smallTrig61 + zerohack, WMUL, lowMe);
  readCarryFusedLine(inF2, uF2, line, lowMe);
  fft_WIDTH1(ldsF2 + zerohack, uF2, smallTrigF2 + zerohack, WMUL, lowMe);
  readCarryFusedLine(in31, u31, line, lowMe);
#if QR25
  qFFT(lds31,u31,dualTab,WMUL,lowMe);
#else
  fft_WIDTH1(lds31 + zerohack, u31, smallTrig31 + zerohack, WMUL, lowMe);
#endif
#elif CF_IN == 5
  readCarryFusedLine(in61, u61, line, lowMe);
  fft_WIDTH1(lds61 + zerohack, u61, smallTrig61 + zerohack, WMUL, lowMe);
  readCarryFusedLine(in31, u31, line, lowMe);
#if QR25
  qFFT(lds31,u31,dualTab,WMUL,lowMe);
#else
  fft_WIDTH1(lds31 + zerohack, u31, smallTrig31 + zerohack, WMUL, lowMe);
#endif
  readCarryFusedLine(inF2, uF2, line, lowMe);
  fft_WIDTH1(ldsF2 + zerohack, uF2, smallTrigF2 + zerohack, WMUL, lowMe);
#elif CF_IN==6
  readCarryFusedLine(inF2, uF2, line, lowMe);
  readCarryFusedLine(in31, u31, line, lowMe);
  readCarryFusedLine(in61, u61, line, lowMe);
  fft_WIDTH1(ldsF2 + zerohack, uF2, smallTrigF2 + zerohack, WMUL, lowMe);
#if QR25
  qFFT(lds31,u31,dualTab,WMUL,lowMe);
#else
  fft_WIDTH1(lds31 + zerohack, u31, smallTrig31 + zerohack, WMUL, lowMe);
#endif
  fft_WIDTH1(lds61 + zerohack, u61, smallTrig61 + zerohack, WMUL, lowMe);
#elif CF_IN==7
  readCarryFusedLine(in61, u61, line, lowMe);
  readCarryFusedLine(in31, u31, line, lowMe);
  readCarryFusedLine(inF2, uF2, line, lowMe);
  fft_WIDTH1(lds61 + zerohack, u61, smallTrig61 + zerohack, WMUL, lowMe);
#if QR25
  qFFT(lds31,u31,dualTab,WMUL,lowMe);
#else
  fft_WIDTH1(lds31 + zerohack, u31, smallTrig31 + zerohack, WMUL, lowMe);
#endif
  fft_WIDTH1(ldsF2 + zerohack, uF2, smallTrigF2 + zerohack, WMUL, lowMe);
#else
  readCarryFusedLine(inF2, uF2, line, lowMe);
  fft_WIDTH1(ldsF2 + zerohack, uF2, smallTrigF2 + zerohack, WMUL, lowMe);
  readCarryFusedLine(in31, u31, line, lowMe);
#if QR25
  qFFT(lds31,u31,dualTab,WMUL,lowMe);
#else
  fft_WIDTH1(lds31 + zerohack, u31, smallTrig31 + zerohack, WMUL, lowMe);
#endif
  readCarryFusedLine(in61, u61, line, lowMe);
  fft_WIDTH1(lds61 + zerohack, u61, smallTrig61 + zerohack, WMUL, lowMe);
#endif
#else
  dependentLaunchWait();   // Previous kernel was fftMiddleOutGF61

  readCarryFusedLines(inF2, uF2, gr, me, line, lowMe);
  fft_WIDTH1(ldsF2 + zerohack, uF2, smallTrigF2 + zerohack, WMUL, lowMe);

  readCarryFusedLines(in31, u31, gr, me, line, lowMe);
  fft_WIDTH1(lds31 + zerohack, u31, smallTrig31 + zerohack, WMUL, lowMe);

  readCarryFusedLines(in61, u61, gr, me, line, lowMe);
  fft_WIDTH1(lds61 + zerohack, u61, smallTrig61 + zerohack, WMUL, lowMe);
#endif

  Word2 wu[NW];
  u32 me_frac_bits = fracBits(lowMe * H * 2);
#if !NVIDIAGPU || CUDA_BACKEND
  F2 weights = fancyMul(TFLOAD(&THREAD_WEIGHTS[lowMe]), TSLOAD(&THREAD_WEIGHTS[G_W + line]));
  u32 line_frac_bits = fracBits(line * 2);
  u32 base_frac_bits = me_frac_bits + line_frac_bits;
  weights.x = optionalDouble(weights.x, base_frac_bits > line_frac_bits);
  weights.y = optionalHalve(weights.y, base_frac_bits > line_frac_bits);
#else
  F2 weights = fancyMul(TFLOAD(&THREAD_WEIGHTS[lowMe]), CONST_THREAD_WEIGHTS[line % 64]);
  u32 partialLine_frac_bits = fracBits((line % 64) * 2);
  u32 base_frac_bits = me_frac_bits + partialLine_frac_bits;
  weights.x = optionalDouble(weights.x, base_frac_bits > partialLine_frac_bits);
  weights.y = optionalHalve(weights.y, base_frac_bits > partialLine_frac_bits);
  weights = fancyMul(weights, CONST_THREAD_WEIGHTS[64 + line / 64]);
  partialLine_frac_bits = fracBits(((line / 64) * 64) * 2);
  base_frac_bits = base_frac_bits + partialLine_frac_bits;
  weights.x = optionalDouble(weights.x, base_frac_bits > partialLine_frac_bits);
  weights.y = optionalHalve(weights.y, base_frac_bits > partialLine_frac_bits);
#endif

  CFcarry carry[NW+1];

  float roundMax = 0;
  float carryMax = 0;

  u32 word_index = (lowMe * H + line) * 2;

  // Weight is 2^[ceil(qj / n) - qj/n] where j is the word index, q is the Mersenne exponent, and n is the number of words.
  // Let s be the shift amount for word 1.  The shift amount for word x is ceil(x * (s - 1) + num_big_words_less_than_x) % 31.
  const u32 m31_log2_root_two = LOG2_ROOT_TWO31;
  const u32 m31_bigword_weight_shift = (NWORDS - EXP % NWORDS) * m31_log2_root_two % 31;
  const u32 m31_bigword_weight_shift_minus1 = (m31_bigword_weight_shift + 30) % 31;
  const u32 m61_log2_root_two = LOG2_ROOT_TWO61;
  const u32 m61_bigword_weight_shift = (NWORDS - EXP % NWORDS) * m61_log2_root_two % 61;
#if WAVEFRONT_R2
  const u32 m61_bigword_weight_shift_minus1 = (m61_bigword_weight_shift + 60) % 61;
#else
  u32 m61_bigword_weight_shift_minus1 = (m61_bigword_weight_shift + 60) % 61;
  HIDE_ZERO(m61_bigword_weight_shift_minus1);
#endif

  // Derive the big vs. little flags from the fractional number of bits in each word.
  // Create a 64-bit counter that tracks both weight shifts and frac_bits (adding 0xFFFFFFFF to effect the ceil operation required for weight shift).
  union { uint2 a; u64 b; } m31_combo, m61_combo;
#define frac_bits           m31_combo.a[0]
#define m31_weight_shift    m31_combo.a[1]
#define m31_combo_counter   m31_combo.b
#define m61_weight_shift    m61_combo.a[1]
#define m61_combo_counter   m61_combo.b

  const u64 m31_combo_step = make_u64(m31_bigword_weight_shift_minus1, FRAC_BPW_HI);
#if WAVEFRONT_R2
  const u64 m31_combo_bigstep = (comboFracBits(G_W * H * 2 - 1) + make_u64((G_W * H * 2 - 1) * m31_bigword_weight_shift_minus1, 0)) % (31ULL << 32);
  m31_combo_counter = comboFracBits(word_index) + make_u64(word_index * m31_bigword_weight_shift_minus1, 0xFFFFFFFF);
  m31_weight_shift = m31_weight_shift % 31;
  u64 m31_starting_combo_counter = m31_combo_counter;     // Save starting counter before adding log2_NWORDS+1 for applying weights after carry propagation
  const u64 m61_combo_step = make_u64(m61_bigword_weight_shift_minus1, FRAC_BPW_HI);
  const u64 m61_combo_bigstep = (comboFracBits(G_W * H * 2 - 1) + make_u64((G_W * H * 2 - 1) * m61_bigword_weight_shift_minus1, 0)) % (61ULL << 32);
  m61_combo_counter = comboFracBits(word_index) + make_u64(word_index * m61_bigword_weight_shift_minus1, 0xFFFFFFFF);
  m61_weight_shift = m61_weight_shift % 61;
  u64 m61_starting_combo_counter = m61_combo_counter;     // Save starting counter before adding log2_NWORDS+1 for applying weights after carry propagation

  // We also adjust shift amount for the fact that NTT returns results multiplied by 2*NWORDS.
  const u32 log2_NWORDS = (WIDTH == 256 ? 8 : WIDTH == 512 ? 9 : WIDTH == 1024 ? 10 : WIDTH == 2048 ? 11 : 12) +
                          LOG2_MIDDLE_NTT +
                          (SMALL_HEIGHT == 256 ? 8 : SMALL_HEIGHT == 512 ? 9 : SMALL_HEIGHT == 1024 ? 10 : SMALL_HEIGHT == 2048 ? 11 : 12) + 1;
  m31_weight_shift = adjust_m31_weight_shift(m31_weight_shift + log2_NWORDS + 1);
  m61_weight_shift = adjust_m61_weight_shift(m61_weight_shift + log2_NWORDS + 1);
#else
  const u64 m31_combo_bigstep = (comboFracBits(G_W * H * 2 - 1) + make_u64((G_W * H * 2 - 1) * m31_bigword_weight_shift_minus1, 0)) % ((u64) 31 << 32);
  m31_combo_counter = comboFracBits(word_index) + make_u64(word_index * m31_bigword_weight_shift_minus1 + NTT_INV_SHIFT(31), 0xFFFFFFFF);
  m31_weight_shift = m31_weight_shift % 31;
  // The first loop's shifts are k + NTT_INV_SHIFT, the second's k + NTT_FWD_SHIFT (see weight.cl)
  const u64 m61_combo_step = make_u64(m61_bigword_weight_shift_minus1, FRAC_BPW_HI);
  const u64 m61_combo_bigstep = (comboFracBits(G_W * H * 2 - 1) + make_u64((G_W * H * 2 - 1) * m61_bigword_weight_shift_minus1, 0)) % ((u64) 61 << 32);
  m61_combo_counter = comboFracBits(word_index) + make_u64(word_index * m61_bigword_weight_shift_minus1 + NTT_INV_SHIFT(61), 0xFFFFFFFF);
  m61_weight_shift = m61_weight_shift % 61;
#endif

  // Apply the inverse weights and carry propagate pairs to generate the output carries

  F invBase = weights.x, invBase2 = invBase + invBase;     // Pre-doubled: fancyMul(2a, b) is exactly 2 * fancyMul(a, b)
#if WAVEFRONT_R2
#if HYBRID_WEIGHT_TABLE
  HybridWtTab hpwTable = (HybridWtTab)(THREAD_WEIGHTS + WIDTH + BIG_HEIGHT);
  u32 hpwIdx = line * WIDTH + lowMe;
  u32 hpwKept[NW];
#endif
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (u32 i = 0; i < NW; ++i) {
#if HYBRID_WEIGHT_TABLE
    u32 packed = hpwKept[i] = hpwLoad1(hpwTable, hpwIdx, i);
    F2 pw0, pw1;
    pfaWeightsPacked(lowMe, i, line, THREAD_WEIGHTS, packed, &pw0, &pw1);
    F invWeight1 = pw0.x, invWeight2 = pw1.x;
    bool biglit0 = (packed & HPW_BIG0) != 0, biglit1 = (packed & HPW_BIG1) != 0;
    u32 m31_weight_shift0 = hpwShr31(packed, 0), m31_weight_shift1 = hpwShr31(packed, 1);
    u32 m61_weight_shift0 = hpwShr61(packed, 0), m61_weight_shift1 = hpwShr61(packed, 1);
#else
#if PFA
#if PFA_CARRY_SEED
    m31_combo_counter = pfaStoredCombo(seed, i, 31, m31_bigword_weight_shift_minus1, log2_NWORDS + 1);
#else
    m31_combo_counter = pfaComboI(lowMe, i, line, 31, m31_bigword_weight_shift_minus1, log2_NWORDS + 1);
#endif
#if PFA_CARRY_SEED
    m61_combo_counter = pfaStoredCombo(seed, i, 61, m61_bigword_weight_shift_minus1, log2_NWORDS + 1);
#else
    m61_combo_counter = pfaComboI(lowMe, i, line, 61, m61_bigword_weight_shift_minus1, log2_NWORDS + 1);
#endif
#endif
    // Generate the FP32 weights and second GF31 and GF61 weight shift
    F invWeight1 = i == 0 ? invBase : fancyMul(frac_bits > base_frac_bits ? invBase2 : invBase, iweightStep(i));
    F invWeight2 = optionalDouble(fancyMul(invWeight1, IWEIGHT_STEP), frac_bits + FRAC_BPW_HI > FRAC_BPW_HI);
#if PFA
#if PFA_CARRY_SEED == 2
    { F2 pw0, pw1; pfaWeightsFromMask(lowMe, i, line, seed, THREAD_WEIGHTS, &pw0, &pw1); invWeight1 = pw0.x; invWeight2 = pw1.x; }
#elif PFA_CARRY_SEED
    { F2 pw0, pw1; pfaWeightsOf(lowMe + i * G_W, line % PFA_BH, pfaRowI(seed.y >> 11, i), THREAD_WEIGHTS, &pw0, &pw1); invWeight1 = pw0.x; invWeight2 = pw1.x; }
#else
    { F2 pw0, pw1; pfaWeightsI(lowMe, i, line, THREAD_WEIGHTS, &pw0, &pw1); invWeight1 = pw0.x; invWeight2 = pw1.x; }
#endif
#endif
    u32 m31_weight_shift0 = m31_weight_shift;
    m31_combo_counter += m31_combo_step;
    m31_weight_shift = adjust_m31_weight_shift(m31_weight_shift);
    u32 m31_weight_shift1 = m31_weight_shift;
    u32 m61_weight_shift0 = m61_weight_shift;
    m61_combo_counter += m61_combo_step;
    m61_weight_shift = adjust_m61_weight_shift(m61_weight_shift);
    u32 m61_weight_shift1 = m61_weight_shift;

    // Generate big-word/little-word flags
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
    bool biglit1 = frac_bits >= -FRAC_BPW_HI;   // Same as frac_bits + FRAC_BPW_HI <= FRAC_BPW_HI;

#endif
    // Apply the inverse weights, optionally compute roundoff error, and convert to integer.  Also apply MUL3 here.
    // Then propagate carries through two words (the first carry does not have to be accurately calculated because it will
    // be accurately calculated by carryFinal later on).  The second carry must be accurate for output to the carry shuttle.
#if QR25
    wu[i]=qrecover(uF2[i],u31[i],u61[i],qrescale(dualTab,lowMe+i*64,line,packed,false),
                   invWeight1,invWeight2,m61_weight_shift0,m61_weight_shift1,biglit0,biglit1,
                   &carry[i],&roundMax,&carryMax);
#else
    wu[i] = weightAndCarryPairSloppy(SWAP_XY(uF2[i]), SWAP_XY(u31[i]), SWAP_XY(u61[i]), invWeight1, invWeight2, m31_weight_shift0, m31_weight_shift1, m61_weight_shift0, m61_weight_shift1,
                      // For an LL test, add -2 as the very initial "carry in"
                      // We'd normally use logical &&, but the compiler whines with warning and bitwise fixes it
                      LL != 0, CFCARRY((LL & (i == 0) & (line==0) & (me == 0)) ? -2 : 0), biglit0, biglit1, &carry[i], &roundMax, &carryMax);

    // Generate weight shifts and frac_bits for next pair
#endif
    m31_combo_counter += m31_combo_bigstep;
    m31_weight_shift = adjust_m31_weight_shift(m31_weight_shift);
    m61_combo_counter += m61_combo_bigstep;
    m61_weight_shift = adjust_m61_weight_shift(m61_weight_shift);
  }
  m31_combo_counter = m31_starting_combo_counter;     // Restore starting counter for applying weights after carry propagation
  m61_combo_counter = m61_starting_combo_counter;
#else
  // With NTT_WEIGHT_TABLE the weight shifts and big-word flags come from the table (see weight.cl) and the counters go unused
  NttWtTab nttWeights = (NttWtTab) (THREAD_WEIGHTS + (PFA ? WIDTH : G_W) + BIG_HEIGHT);   // after the FP weights
  u32 ntwIdx = line * WIDTH + lowMe;
  u32 ntwKept[NW];
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (u32 i = 0; i < NW; ++i) {
    u32 ntwE = 0;
    if (NTT_WEIGHT_TABLE) { ntwE = ntwKept[i] = ntwLoad1(nttWeights, ntwIdx, i); }
#if PFA
    m31_combo_counter = pfaComboI(lowMe, i, line, 31, m31_bigword_weight_shift_minus1, NTT_INV_SHIFT(31));
    m61_combo_counter = pfaComboI(lowMe, i, line, 61, m61_bigword_weight_shift_minus1, NTT_INV_SHIFT(61));
#endif
    // Generate the FP32 weights and second GF31 and GF61 weight shift
    bool wrap = NTT_WEIGHT_TABLE ? (ntwE & NTW_WRAP) != 0 : frac_bits > base_frac_bits;
    bool wrap1 = NTT_WEIGHT_TABLE ? (ntwE & NTW_WRAP1) != 0 : frac_bits + FRAC_BPW_HI > FRAC_BPW_HI;
    F invWeight1 = i == 0 ? invBase : fancyMul(wrap ? invBase2 : invBase, iweightStep(i));
    F invWeight2 = optionalDouble(fancyMul(invWeight1, IWEIGHT_STEP), wrap1);
#if PFA
    { F2 pw0, pw1; if (NTT_WEIGHT_TABLE) { pfaWeightsIW(lowMe, i, line, THREAD_WEIGHTS, wrap, wrap1, &pw0, &pw1); }
      else { pfaWeightsI(lowMe, i, line, THREAD_WEIGHTS, &pw0, &pw1); } invWeight1 = pw0.x; invWeight2 = pw1.x; }
#endif
    u32 m31_weight_shift0 = m31_weight_shift;
    u32 m61_weight_shift0 = m61_weight_shift;
    CF_HI32_STEP(m31_combo_step, m61_combo_step);
    u32 m31_weight_shift1 = m31_weight_shift;
    u32 m61_weight_shift1 = m61_weight_shift;

    // Generate big-word/little-word flags
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
    bool biglit1 = frac_bits >= -FRAC_BPW_HI;   // Same as frac_bits + FRAC_BPW_HI <= FRAC_BPW_HI;
    if (NTT_WEIGHT_TABLE) {
      m31_weight_shift0 = ntwShr31(ntwE, 0); m31_weight_shift1 = ntwShr31(ntwE, 1);
      m61_weight_shift0 = ntwShr61(ntwE, 0); m61_weight_shift1 = ntwShr61(ntwE, 1);
      biglit0 = ntwE & NTW_BIG0; biglit1 = ntwE & NTW_BIG1;
    }

    // Apply the inverse weights, optionally compute roundoff error, and convert to integer.  Also apply MUL3 here.
    // Then propagate carries through two words (the first carry does not have to be accurately calculated because it will
    // be accurately calculated by carryFinal later on).  The second carry must be accurate for output to the carry shuttle.
    wu[i] = weightAndCarryPairSloppy(SWAP_XY(uF2[i]), SWAP_XY(u31[i]), SWAP_XY(u61[i]), invWeight1, invWeight2, m31_weight_shift0, m31_weight_shift1, m61_weight_shift0, m61_weight_shift1,
                      // For an LL test, add -2 as the very initial "carry in"
                      // We'd normally use logical &&, but the compiler whines with warning and bitwise fixes it
                      LL != 0, CFCARRY((LL & (i == 0) & (line==0) & (me == 0)) ? -2 : 0), biglit0, biglit1, &carry[i], &roundMax, &carryMax);

    // Generate weight shifts and frac_bits for next pair
    CF_HI32_STEP(m31_combo_bigstep, m61_combo_bigstep);
  }
  // Restart the counters for the second loop, recomputed (see the GF31 kernels)
  m31_combo_counter = comboFracBits(word_index) + make_u64(word_index * m31_bigword_weight_shift_minus1 + NTT_FWD_SHIFT(31), 0xFFFFFFFF);
  m31_weight_shift = m31_weight_shift % 31;
  m61_combo_counter = comboFracBits(word_index) + make_u64(word_index * m61_bigword_weight_shift_minus1 + NTT_FWD_SHIFT(61), 0xFFFFFFFF);
  m61_weight_shift = m61_weight_shift % 61;
#endif

  // Write out our carries for the last line in this group. Only groups 0 to H/WMUL-1 need to write carries out.
  // Group H/WMUL is a duplicate of group 0 (producing the same results) so we don't care about that group writing out,
  // but it's fine either way.
  // AMD's OpenCL Windows compiler generates warnings about always true if statements for WMUL-1.  So instead an #if is required
#if WMUL == 1
  if (gr < H) {
#else
  if (gr < H / WMUL && me >= (WMUL-1) * G_W) {
#endif
#if WAVEFRONT_R2
    csWaitSlotFree(ready, gr, lowMe);
    for (i32 i = 0; i < NW; ++i) { csStore(carryShuttle, CS_SLOT(gr) * WIDTH + CarryShuttleAccess(lowMe, i), carry[i]); }
#else
    for (i32 i = 0; i < NW; ++i) { csStore(carryShuttle, gr * WIDTH + CarryShuttleAccess(lowMe, i), carry[i]); }
#endif

    // Tell next group that its carries are ready
    csReleaseFence();
#if !OLD_FENCE
    sync();   // Make sure all lanes have completed the CSSTORE
    if (lowMe % READY_LANES == 0) {
#if WAVEFRONT_R2
      u32 pos = CS_SLOT(gr) * READY_PER_LINE + lowMe / READY_LANES;
      atomic_store((global atomic_uint *) &ready[pos], CS_FULL(gr));
#else
      u32 pos = gr * READY_PER_LINE + lowMe / READY_LANES;
      atomic_store((global atomic_uint *) &ready[pos], 1);
#endif
    }
#endif
  }

#if OLD_FENCE
  // Order the carry stores ahead of the ready flag.  This barrier must be reached by every work-item of the
  // workgroup: gr is uniform, but "me >= (WMUL-1) * G_W" is not, and a barrier under divergent control flow
  // is undefined.  No barrier is needed when a sub-workgroup is a single wavefront.
  if (gr < H / WMUL) {
    bar(G_W);
#if WMUL == 1
#if WAVEFRONT_R2
    if (lowMe == 0) { atomic_store((global atomic_uint *) &ready[CS_SLOT(gr)], CS_FULL(gr)); }
#else
    if (lowMe == 0) { atomic_store((global atomic_uint *) &ready[gr], 1); }
#endif
#else
#if WAVEFRONT_R2
    if (me >= (WMUL-1) * G_W && lowMe == 0) { atomic_store((global atomic_uint *) &ready[CS_SLOT(gr)], CS_FULL(gr)); }
#else
    if (me >= (WMUL-1) * G_W && lowMe == 0) { atomic_store((global atomic_uint *) &ready[gr], 1); }
#endif
#endif
  }
#endif

  // Group zero will be redone when gr == H / WMUL
  if (gr == 0) { signalLinesRead(ready); return; }

  // The redo of line 0 takes its carries from column x - 1 of the last line.  With PFA so do the other lines that are multiples of PFA_BH.
#if PFA
  bool rotatedCarries = pfaRotatedLine(gr * WMUL);
#else
  bool rotatedCarries = gr >= H / WMUL;
#endif

  // Do some work while our carries may not be ready
  setPriority(0);

#if ROE
  updateStats((local u32 *) lds61, G_W * WMUL, H / WMUL, bufROE, roundMax);
#elif STATS & (1 << MUL3)
  updateStats((local u32 *) lds61, G_W * WMUL, H / WMUL, bufROE, carryMax);
#endif

  // Shuffle carries up
  shufl_carries_up(lds61, carry, me, lowMe);

  // Wait until our carries are ready.  The barrier below must be reached by every work-item of the
  // workgroup, so the spin-wait and the barrier sit outside the "me < G_W" guard.
#if OLD_FENCE
#if WAVEFRONT_R2
  if (me == 0) { do { spin(); } while(CS_NOT_FULL(atomic_load_explicit((global atomic_uint *) &ready[CS_SLOT(gr - 1)], memory_order_relaxed, memory_scope_device), gr - 1)); }
#else
  if (me == 0) { do { spin(); } while(!atomic_load_explicit((global atomic_uint *) &ready[gr - 1], memory_order_relaxed, memory_scope_device)); }
#endif
  bar();
#endif
  if (me < G_W) {
#if OLD_FENCE
    csAcquireFence();
    // Clear carry ready flag for next iteration
#if WAVEFRONT_R2
    if (!CS_RING && me == 0) ready[gr - 1] = 0;     // CS_RING: freed after the carries are loaded
#else
    if (me == 0) ready[gr - 1] = 0;
#endif
#else
#if WAVEFRONT_R2
    u32 pos = CS_SLOT(gr - 1) * READY_PER_LINE + me / READY_LANES;
    if (me % READY_LANES == 0) {
      do { spin(); } while(CS_NOT_FULL(atomic_load_explicit((global atomic_uint *) &ready[pos], memory_order_relaxed, memory_scope_device), gr - 1));
#else
    u32 pos = (gr - 1) * READY_PER_LINE + me / READY_LANES;
    if (me % READY_LANES == 0) {
      do { spin(); } while(atomic_load_explicit((global atomic_uint *) &ready[pos], memory_order_relaxed, memory_scope_device) == 0);
#endif
    }
    sync();
    csAcquireFence();
    // Clear carry ready flag for next iteration
#if WAVEFRONT_R2
    if (!CS_RING && me % READY_LANES == 0) ready[(gr - 1) * READY_PER_LINE + me / READY_LANES] = 0;     // CS_RING: freed after the carries are loaded
#else
    if (me % READY_LANES == 0) ready[(gr - 1) * READY_PER_LINE + me / READY_LANES] = 0;
#endif
#endif
    setPriority(1);
  }

#if !OLD_FENCE
  // For the last group the carry reading is shifted, so the per-wavefront ready flags are not enough and a
  // barrier is needed.  gr is uniform but "me < G_W" is not, so the barrier is taken outside that guard and
  // the shuttle reads resume in a second "me < G_W" block.
  if (rotatedCarries) { bar(); }
#endif

  if (me < G_W) {

    // Read from the carryShuttle carries produced by the previous WIDTH group.  Rotate carries from the last WIDTH line.
    // The new carry layout lets the AMD compiler generate global_load_dwordx4 instructions.
    if (!rotatedCarries) {
      #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
      for (i32 i = 0; i < NW; ++i) {
#if WAVEFRONT_R2
        csLoad(carryShuttle, CS_SLOT(gr - 1) * WIDTH + CarryShuttleAccess(me, i), &carry[i]);
#else
        csLoad(carryShuttle, (gr - 1) * WIDTH + CarryShuttleAccess(me, i), &carry[i]);
#endif
      }
    } else {

      #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
      for (i32 i = 0; i < NW; ++i) {
#if WAVEFRONT_R2
        csLoad(carryShuttle, CS_SLOT(gr - 1) * WIDTH + CarryShuttleAccess((me + G_W - 1) % G_W, i), &carry[i]);
#else
        csLoad(carryShuttle, (gr - 1) * WIDTH + CarryShuttleAccess((me + G_W - 1) % G_W, i), &carry[i]);
#endif
      }

      if (me == 0) {
        carry[NW] = carry[NW-1];
        for (i32 i = NW-1; i; --i) { carry[i] = carry[i-1]; }
        carry[0] = carry[NW];
      }
    }
  }
#if WAVEFRONT_R2
  csFreeSlot(ready, gr, me, rotatedCarries);

  // Apply each 32 or 64 bit carry to the 2 words.  Apply weights.
  F base = weights.y, baseHalf = base * 0.5f;              // Pre-halved: fancyMul(a/2, b) is exactly fancyMul(a, b) / 2
#if HYBRID_WEIGHT_TABLE == 2
  OPAQUE(hpwIdx);
#endif
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (i32 i = 0; i < NW; ++i) {
#if HYBRID_WEIGHT_TABLE
    u32 packed = hpwLoad2(hpwTable, hpwIdx, i, hpwKept[i]);
    F2 pw0, pw1;
    pfaWeightsPacked(lowMe, i, line, THREAD_WEIGHTS, packed, &pw0, &pw1);
    F weight1 = pw0.y, weight2 = pw1.y;
    bool biglit0 = (packed & HPW_BIG0) != 0;
    u32 m31_weight_shift0 = hpwShl31(packed, 0, log2_NWORDS + 1), m31_weight_shift1 = hpwShl31(packed, 1, log2_NWORDS + 1);
    u32 m61_weight_shift0 = hpwShl61(packed, 0, log2_NWORDS + 1), m61_weight_shift1 = hpwShl61(packed, 1, log2_NWORDS + 1);
#else
#if PFA
#if PFA_CARRY_SEED
    m31_combo_counter = pfaStoredCombo(seed, i, 31, m31_bigword_weight_shift_minus1, 0);
#else
    m31_combo_counter = pfaComboI(lowMe, i, line, 31, m31_bigword_weight_shift_minus1, 0);
#endif
#if PFA_CARRY_SEED
    m61_combo_counter = pfaStoredCombo(seed, i, 61, m61_bigword_weight_shift_minus1, 0);
#else
    m61_combo_counter = pfaComboI(lowMe, i, line, 61, m61_bigword_weight_shift_minus1, 0);
#endif
#endif
    // Calculate inverse weights
    F weight1 = i == 0 ? base : fancyMul(frac_bits > base_frac_bits ? baseHalf : base, fweightStep(i));
    F weight2 = optionalHalve(fancyMul(weight1, WEIGHT_STEP), frac_bits + FRAC_BPW_HI > FRAC_BPW_HI);
#if PFA
#if PFA_CARRY_SEED == 2
    { F2 pw0, pw1; pfaWeightsFromMask(lowMe, i, line, seed, THREAD_WEIGHTS, &pw0, &pw1); weight1 = pw0.y; weight2 = pw1.y; }
#elif PFA_CARRY_SEED
    { F2 pw0, pw1; pfaWeightsOf(lowMe + i * G_W, line % PFA_BH, pfaRowI(seed.y >> 11, i), THREAD_WEIGHTS, &pw0, &pw1); weight1 = pw0.y; weight2 = pw1.y; }
#else
    { F2 pw0, pw1; pfaWeightsI(lowMe, i, line, THREAD_WEIGHTS, &pw0, &pw1); weight1 = pw0.y; weight2 = pw1.y; }
#endif
#endif
    // Generate the second weight shifts
    u32 m31_weight_shift0 = m31_weight_shift;
    m31_combo_counter += m31_combo_step;
    m31_weight_shift = adjust_m31_weight_shift(m31_weight_shift);
    u32 m31_weight_shift1 = m31_weight_shift;
    u32 m61_weight_shift0 = m61_weight_shift;
    m61_combo_counter += m61_combo_step;
    m61_weight_shift = adjust_m61_weight_shift(m61_weight_shift);
    u32 m61_weight_shift1 = m61_weight_shift;
    // Generate big-word/little-word flag, propagate final carry
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
#endif
#if QR25
    wu[i]=qfinish(wu[i],carry[i],biglit0);
#else
    wu[i] = carryFinal(wu[i], carry[i], biglit0);
#endif
    // With FUSE_WEIGHT_BUTTERFLY the "high" half's weights are parked here and applied by FMA in the first butterfly below
    if (!FUSE_WEIGHT_BUTTERFLY || i < NW/2) uF2[i] = U2(weight1 * wu[i].x, weight2 * wu[i].y); else uF2[i] = U2(weight1, weight2);
#if QR25
    u31[i]=qformFull(dualTab,lowMe+i*64,line,packed,wu[i].x,wu[i].y);
#elif FASTBITS_ON && (FASTBITS&16)
    u31[i]=U2(shl(cfReduce31(wu[i].x),m31_weight_shift0),shl(cfReduce31(wu[i].y),m31_weight_shift1));
#else
    u31[i] = U2(shl(make_Z31(wu[i].x), m31_weight_shift0), shl(make_Z31(wu[i].y), m31_weight_shift1));
#endif
#if FASTBITS_ON && (FASTBITS&2)
    u61[i]=U2(cfRotateOut(wu[i].x,61-m61_weight_shift0),cfRotateOut(wu[i].y,61-m61_weight_shift1));
#elif GF61_ROT & 1
    u61[i] = U2(rot61Weight(make_Z61(wu[i].x),61-m61_weight_shift0),rot61Weight(make_Z61(wu[i].y),61-m61_weight_shift1));
#else
    u61[i] = U2(shl(make_Z61(wu[i].x), m61_weight_shift0), shl(make_Z61(wu[i].y), m61_weight_shift1));
#endif

    // Generate weight shifts and frac_bits for next pair
    m31_combo_counter += m31_combo_bigstep;
    m31_weight_shift = adjust_m31_weight_shift(m31_weight_shift);
    m61_combo_counter += m61_combo_bigstep;
    m61_weight_shift = adjust_m61_weight_shift(m61_weight_shift);
#else

  // Apply each 32 or 64 bit carry to the 2 words.  Apply weights.
  F base = weights.y, baseHalf = base * 0.5f;              // Pre-halved: fancyMul(a/2, b) is exactly fancyMul(a, b) / 2
  if (NTT_WEIGHT_TABLE == 2) { OPAQUE(ntwIdx); }
  #pragma unroll  // A rolled loop indexes the per-pair arrays at run time, which puts them in local memory
  for (i32 i = 0; i < NW; ++i) {
    u32 ntwE = 0;
    if (NTT_WEIGHT_TABLE) { ntwE = ntwLoad2(nttWeights, ntwIdx, i, ntwKept[i]); }
#if PFA
    m31_combo_counter = pfaComboI(lowMe, i, line, 31, m31_bigword_weight_shift_minus1, NTT_FWD_SHIFT(31));
    m61_combo_counter = pfaComboI(lowMe, i, line, 61, m61_bigword_weight_shift_minus1, NTT_FWD_SHIFT(61));
#endif
    // Calculate inverse weights
    bool wrap = NTT_WEIGHT_TABLE ? (ntwE & NTW_WRAP) != 0 : frac_bits > base_frac_bits;
    bool wrap1 = NTT_WEIGHT_TABLE ? (ntwE & NTW_WRAP1) != 0 : frac_bits + FRAC_BPW_HI > FRAC_BPW_HI;
    F weight1 = i == 0 ? base : fancyMul(wrap ? baseHalf : base, fweightStep(i));
    F weight2 = optionalHalve(fancyMul(weight1, WEIGHT_STEP), wrap1);
#if PFA
    { F2 pw0, pw1; if (NTT_WEIGHT_TABLE) { pfaWeightsIW(lowMe, i, line, THREAD_WEIGHTS, wrap, wrap1, &pw0, &pw1); }
      else { pfaWeightsI(lowMe, i, line, THREAD_WEIGHTS, &pw0, &pw1); } weight1 = pw0.y; weight2 = pw1.y; }
#endif
    // Generate the second weight shifts
    u32 m31_weight_shift0 = m31_weight_shift;
    u32 m61_weight_shift0 = m61_weight_shift;
    CF_HI32_STEP(m31_combo_step, m61_combo_step);
    u32 m31_weight_shift1 = m31_weight_shift;
    u32 m61_weight_shift1 = m61_weight_shift;
    // Generate big-word/little-word flag, propagate final carry
    bool biglit0 = frac_bits <= FRAC_BPW_HI;
    if (NTT_WEIGHT_TABLE) {
      m31_weight_shift0 = ntwShr31(ntwE, 0); m31_weight_shift1 = ntwShr31(ntwE, 1);
      m61_weight_shift0 = ntwShr61(ntwE, 0); m61_weight_shift1 = ntwShr61(ntwE, 1);
      biglit0 = ntwE & NTW_BIG0;
    }
    wu[i] = carryFinal(wu[i], carry[i], biglit0);
    // With FUSE_WEIGHT_BUTTERFLY the "high" half's weights are parked here and applied by FMA in the first butterfly below
    if (!FUSE_WEIGHT_BUTTERFLY || i < NW/2) uF2[i] = U2(weight1 * wu[i].x, weight2 * wu[i].y); else uF2[i] = U2(weight1, weight2);
    u31[i] = U2(shl(make_Z31(wu[i].x), m31_weight_shift0), shl(make_Z31(wu[i].y), m31_weight_shift1));
    u61[i] = U2(shl(make_Z61(wu[i].x), m61_weight_shift0), shl(make_Z61(wu[i].y), m61_weight_shift1));

    // Generate weight shifts and frac_bits for next pair
    CF_HI32_STEP(m31_combo_bigstep, m61_combo_bigstep);
#endif
  }

  // To save a few F32 ops we do the first butterfly of the radix-4 or radix-8 step here using FMA to apply half of the weights (see FFT64 above).
  if (FUSE_WEIGHT_BUTTERFLY) {
    for (i32 i = 0; i < NW/2; ++i) {
      F2 weights = uF2[i + NW/2];                                   // The weights of the high half, parked in uF2 above
      uF2[i + NW/2] = U2((F) wu[i + NW/2].x, (F) wu[i + NW/2].y);   // The FFT values to apply the weights to are in wu.
      X2ad(uF2[i], uF2[i + NW/2], weights);                         // Compute uF2[i] +/- weights * uF2[i+NW/2]
    }
  }

#if WAVEFRONT_R2
#if CF_OUT == 1
  fft_WIDTH2(ldsF2, uF2, smallTrigF2, WMUL, lowMe);
  if (gr == H / WMUL) { waitLinesRead(ready); }
  writeCarryFusedLine(uF2, outF2, line, lowMe);
  fft_WIDTH2(lds61, u61, smallTrig61, WMUL, lowMe);
  writeCarryFusedLine(u61, out61, line, lowMe);
#if QR25
  qFFT(lds31,u31,dualTab,WMUL,lowMe);
#else
  fft_WIDTH2(lds31, u31, smallTrig31, WMUL, lowMe);
#endif
  writeCarryFusedLine(u31, out31, line, lowMe);
  dependentLaunch();   // Next kernel will be fftMiddleInFP32
#elif CF_OUT == 2
#if QR25
  qFFT(lds31,u31,dualTab,WMUL,lowMe);
#else
  fft_WIDTH2(lds31, u31, smallTrig31, WMUL, lowMe);
#endif
  if (gr == H / WMUL) { waitLinesRead(ready); }
  writeCarryFusedLine(u31, out31, line, lowMe);
  fft_WIDTH2(ldsF2, uF2, smallTrigF2, WMUL, lowMe);
  writeCarryFusedLine(uF2, outF2, line, lowMe);
  fft_WIDTH2(lds61, u61, smallTrig61, WMUL, lowMe);
  writeCarryFusedLine(u61, out61, line, lowMe);
  dependentLaunch();   // Next kernel will be fftMiddleInFP32
#elif CF_OUT == 3
#if QR25
  qFFT(lds31,u31,dualTab,WMUL,lowMe);
#else
  fft_WIDTH2(lds31, u31, smallTrig31, WMUL, lowMe);
#endif
  if (gr == H / WMUL) { waitLinesRead(ready); }
  writeCarryFusedLine(u31, out31, line, lowMe);
  fft_WIDTH2(lds61, u61, smallTrig61, WMUL, lowMe);
  writeCarryFusedLine(u61, out61, line, lowMe);
  fft_WIDTH2(ldsF2, uF2, smallTrigF2, WMUL, lowMe);
  writeCarryFusedLine(uF2, outF2, line, lowMe);
  dependentLaunch();   // Next kernel will be fftMiddleInFP32
#elif CF_OUT == 4
  fft_WIDTH2(lds61, u61, smallTrig61, WMUL, lowMe);
  if (gr == H / WMUL) { waitLinesRead(ready); }
  writeCarryFusedLine(u61, out61, line, lowMe);
  fft_WIDTH2(ldsF2, uF2, smallTrigF2, WMUL, lowMe);
  writeCarryFusedLine(uF2, outF2, line, lowMe);
#if QR25
  qFFT(lds31,u31,dualTab,WMUL,lowMe);
#else
  fft_WIDTH2(lds31, u31, smallTrig31, WMUL, lowMe);
#endif
  writeCarryFusedLine(u31, out31, line, lowMe);
  dependentLaunch();   // Next kernel will be fftMiddleInFP32
#elif CF_OUT == 5
  fft_WIDTH2(lds61, u61, smallTrig61, WMUL, lowMe);
  if (gr == H / WMUL) { waitLinesRead(ready); }
  writeCarryFusedLine(u61, out61, line, lowMe);
#if QR25
  qFFT(lds31,u31,dualTab,WMUL,lowMe);
#else
  fft_WIDTH2(lds31, u31, smallTrig31, WMUL, lowMe);
#endif
  writeCarryFusedLine(u31, out31, line, lowMe);
  fft_WIDTH2(ldsF2, uF2, smallTrigF2, WMUL, lowMe);
  writeCarryFusedLine(uF2, outF2, line, lowMe);
  dependentLaunch();   // Next kernel will be fftMiddleInFP32
#else
  fft_WIDTH2(ldsF2, uF2, smallTrigF2, WMUL, lowMe);
  if (gr == H / WMUL) { waitLinesRead(ready); }
  writeCarryFusedLine(uF2, outF2, line, lowMe);
  dependentLaunch();   // Next kernel will be fftMiddleInFP32
#if QR25
  qFFT(lds31,u31,dualTab,WMUL,lowMe);
#else
  fft_WIDTH2(lds31, u31, smallTrig31, WMUL, lowMe);
#endif
  writeCarryFusedLine(u31, out31, line, lowMe);
  fft_WIDTH2(lds61, u61, smallTrig61, WMUL, lowMe);
  writeCarryFusedLine(u61, out61, line, lowMe);
#endif
#else
  fft_WIDTH2(ldsF2, uF2, smallTrigF2, WMUL, lowMe);
  if (gr == H / WMUL) { waitLinesRead(ready); }
  writeCarryFusedLines(uF2, outF2, gr, me, line, lowMe);

  dependentLaunch();   // Next kernel will be fftMiddleInFP32

  fft_WIDTH2(lds31, u31, smallTrig31, WMUL, lowMe);
  writeCarryFusedLines(u31, out31, gr, me, line, lowMe);

  fft_WIDTH2(lds61, u61, smallTrig61, WMUL, lowMe);
  writeCarryFusedLines(u61, out61, gr, me, line, lowMe);
#endif
}


#else
error - missing CarryFused kernel implementation
#endif
