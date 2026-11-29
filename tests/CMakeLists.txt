include(Catch)

add_executable(blz_unit_tests
  unit/test_sha256.cpp
  unit/test_csv.cpp
  unit/test_prepare.cpp
  unit/test_dataset.cpp
  unit/test_blzg.cpp
  unit/test_npy.cpp
  unit/test_stats.cpp
  unit/test_features.cpp
  unit/test_fuzz_gen.cpp
  unit/test_exhaustive.cpp
  unit/test_clean_oracle.cpp
  unit/test_clean_vstats.cpp
  unit/test_metrics.cpp
  unit/test_dsl_expr.cpp
  unit/test_dsl_expand.cpp
  unit/test_dsl_lower.cpp
  unit/test_dsl_specs.cpp
  unit/test_index.cpp
  unit/test_cpu_backend.cpp
  unit/test_codegen.cpp
  unit/test_profile.cpp
  unit/test_triggers.cpp
  unit/test_block_sink.cpp
  unit/test_chunk_driver.cpp
  unit/test_metamorphic.cpp
  unit/test_gt_join.cpp
  unit/test_coverage.cpp
  unit/test_sweep.cpp
  unit/test_slab_scc.cpp
  unit/test_fusion.cpp
  unit/test_clean.cpp
  unit/test_l3.cpp)
if(BLZ_WITH_XGBOOST)
  target_sources(blz_unit_tests PRIVATE unit/test_xgb.cpp)
endif()
if(BLZ_ENABLE_CUDA)
  target_sources(blz_unit_tests PRIVATE unit/test_cuda_backend.cpp unit/test_pack_fuse.cpp unit/test_clean_cuda.cpp)
endif()
target_link_libraries(blz_unit_tests PRIVATE blz_core blz_codegen Catch2::Catch2WithMain rapidcheck)
# The vertex-statistics references must round as clean_oracle.cpp does (SPEC v3 R8).
set_source_files_properties(unit/test_clean_oracle.cpp unit/test_clean_vstats.cpp PROPERTIES
  COMPILE_OPTIONS -ffp-contract=off)
target_compile_definitions(blz_unit_tests PRIVATE
  BLZ_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}/tmp"
  BLZ_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
catch_discover_tests(blz_unit_tests PROPERTIES LABELS fast)

# SPEC §16 P3: the front end accepts the whole pattern library.
add_test(NAME blzc_check_library COMMAND blzc --check-only ${BLZ_PATTERN_SPECS})
set_tests_properties(blzc_check_library PROPERTIES LABELS fast)

# SPEC §13.4: the generated code equals tests/snapshots/, the fusions included (SPEC v2 §8 S7).
# After reviewing a change, update with
#   (cd <source> && blzc --fuse clean_fan_in,clean_deg_in --fuse clean_fan_out,clean_deg_out
#      patterns/clean/*.yaml --snapshots tests/snapshots --update-snapshots)
add_test(NAME blzc_snapshots
  COMMAND blzc ${BLZ_FUSE_ARGS} ${BLZ_PATTERN_SPECS_REL} --snapshots tests/snapshots
  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(blzc_snapshots PROPERTIES LABELS fast)

# SPEC v2 §10: each blzc --disable variant (§7.2) of a representative spec: clean_sg_gather has
# scans, distinct scans and a count-only intersection; clean_fan_out is the sweep's (§7.1). Update with
#   (cd <source> && blzc <spec> --disable <opt> --snapshots tests/snapshots_disable/<opt> --update-snapshots)
foreach(opt find_start distinct_first degree_order count_only sweep)
  set(spec patterns/clean/clean_sg_gather.yaml)
  if(opt STREQUAL "sweep")
    set(spec patterns/clean/clean_fan_out.yaml)
  endif()
  add_test(NAME blzc_snapshots_disable_${opt}
    COMMAND blzc ${spec} --disable ${opt} --snapshots tests/snapshots_disable/${opt}
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
  set_tests_properties(blzc_snapshots_disable_${opt} PROPERTIES LABELS fast)
endforeach()

# SPEC v3 §4.3, L2: the bounded code check at its smoke bound, in seconds: every graph of <= 4 edges
# over <= 4 nodes with ts in [0, 3), at the windows 1..3 (every block has nonzero rows), on
# clean_all (every clean pattern and vstats), also with each graph alone at a work limit of 1
# binding (R11's stop eids); and T4, the index primitives' contracts. CUDA builds also run cuda and
# cuda --fuse --pack. The full suite is verify/codegen.sh (label verify, below). The
# l2_smoke_chunks_* tests run the backends through the chunk driver in chunks of 1, 2 and 3 triggers
# (fuzz-diff --chunk-rows, SPEC v3 H7): cpu at the smoke bound; the GPU on clean_all at 3 edges, in 256-edge unions
# so that 16 cases' drivers overlap, as a put costs it about 25 us, at H = 2, where both kernels run
# (D-83).
set(BLZ_L2_SMOKE m=4,n=4,t=3)
set(BLZ_L2_PROFILES ${PROJECT_SOURCE_DIR}/configs/profiles/clean_all.yaml)
foreach(prof IN LISTS BLZ_L2_PROFILES)
  get_filename_component(pn ${prof} NAME_WE)
  add_test(NAME l2_smoke_cpu_${pn} COMMAND blz fuzz-diff --bound ${BLZ_L2_SMOKE} --profile ${prof})
  add_test(NAME l2_smoke_cpu_limit1_${pn}
    COMMAND blz fuzz-diff --bound ${BLZ_L2_SMOKE} --batch-edges 1 --work-limit 1 --profile ${prof})
  add_test(NAME l2_smoke_chunks_cpu_${pn} COMMAND blz fuzz-diff --bound ${BLZ_L2_SMOKE} --chunk-rows 1,2,3 --profile ${prof})
  set_tests_properties(l2_smoke_cpu_${pn} l2_smoke_cpu_limit1_${pn} l2_smoke_chunks_cpu_${pn} PROPERTIES LABELS fast)
  if(BLZ_ENABLE_CUDA)
    add_test(NAME l2_smoke_cuda_${pn} COMMAND blz fuzz-diff --backend cuda --bound ${BLZ_L2_SMOKE} --profile ${prof})
    add_test(NAME l2_smoke_cuda_fuse_pack_${pn}
      COMMAND blz fuzz-diff --backend cuda --fuse --pack --bound ${BLZ_L2_SMOKE} --profile ${prof})
    set_tests_properties(l2_smoke_cuda_${pn} l2_smoke_cuda_fuse_pack_${pn} PROPERTIES LABELS fast)
  endif()
endforeach()
if(BLZ_ENABLE_CUDA)
  set(BLZ_L2_CHUNKS_GPU --bound m=3,n=4,t=3 --batch-edges 256 --heavy 2 --chunk-rows 1,2,3
    --profile ${PROJECT_SOURCE_DIR}/configs/profiles/clean_all.yaml)
  add_test(NAME l2_smoke_chunks_cuda COMMAND blz fuzz-diff --backend cuda ${BLZ_L2_CHUNKS_GPU})
  add_test(NAME l2_smoke_chunks_cuda_fuse_pack COMMAND blz fuzz-diff --backend cuda --fuse --pack ${BLZ_L2_CHUNKS_GPU})
  set_tests_properties(l2_smoke_chunks_cuda l2_smoke_chunks_cuda_fuse_pack PROPERTIES LABELS fast)
endif()
add_test(NAME l2_smoke_index_contracts COMMAND blz index-contracts --bound ${BLZ_L2_SMOKE})
set_tests_properties(l2_smoke_index_contracts PROPERTIES LABELS fast)
# The full L2 suite for this build, when it is one of the presets' (build/rel, build/rel-cuda,
# build/dev, build/rel-noopt): `ctest --test-dir build/<preset> -L verify`.
get_filename_component(BLZ_BUILD_NAME ${PROJECT_BINARY_DIR} NAME)
if(PROJECT_BINARY_DIR STREQUAL "${PROJECT_SOURCE_DIR}/build/${BLZ_BUILD_NAME}" AND BLZ_BUILD_NAME MATCHES "^(rel|rel-cuda|dev|rel-noopt)$")
  add_test(NAME verify_codegen COMMAND ${PROJECT_SOURCE_DIR}/verify/codegen.sh ${BLZ_BUILD_NAME})
  set_tests_properties(verify_codegen PROPERTIES LABELS verify TIMEOUT 7200)
endif()
# SPEC v3 §4.3, L3: the RapidCheck properties (unit/test_l3.cpp, tag [l3]) run at fixed seeds with the
# unit tests (label fast), and here at fresh random seeds with ten times the cases (label verify).
# Each prints its seed; a failure also prints the line that reruns it:
#   BLZ_L3_SEED=<seed> BLZ_L3_SCALE=10 build/<preset>/tests/blz_unit_tests "<test name>"
add_test(NAME l3_random COMMAND blz_unit_tests "[l3]")
set_tests_properties(l3_random PROPERTIES LABELS verify ENVIRONMENT "BLZ_L3_SEED=random;BLZ_L3_SCALE=10" TIMEOUT 1800)
# SPEC v3 §4.3, L1: the Lean proofs of the generated code's shortcuts (verify/lean, T3), built from
# scratch, then every proof mutant, when elan's lake is installed ($ELAN_HOME, or the default
# ~/.cache/blz-fv/lean/elan) at configure time. verify/lean/COVERAGE.md maps theorems to code.
set(BLZ_ELAN_BINS $ENV{HOME}/.cache/blz-fv/lean/elan/bin)
if(DEFINED ENV{ELAN_HOME})
  list(PREPEND BLZ_ELAN_BINS $ENV{ELAN_HOME}/bin)
endif()
find_program(BLZ_LAKE lake PATHS ${BLZ_ELAN_BINS} NO_DEFAULT_PATH)
if(BLZ_LAKE)
  get_filename_component(BLZ_ELAN_HOME ${BLZ_LAKE} DIRECTORY)
  get_filename_component(BLZ_ELAN_HOME ${BLZ_ELAN_HOME} DIRECTORY)
  add_test(NAME verify_algorithms COMMAND ${PROJECT_SOURCE_DIR}/verify/algorithms.sh --mutants)
  set_tests_properties(verify_algorithms PROPERTIES LABELS verify ENVIRONMENT "ELAN_HOME=${BLZ_ELAN_HOME}" TIMEOUT 1800)
endif()

# SPEC v2 §3.6: the DG-2 ledger's budget, stop rule and entry checks.
add_test(NAME dg2_ledger_selftest COMMAND python3 ${PROJECT_SOURCE_DIR}/bench/dg2/ledger.py selftest)
set_tests_properties(dg2_ledger_selftest PROPERTIES LABELS fast)

# HI-Small checks (SPEC §13.5): run manually with `ctest -L slow`. Descriptor paths are relative
# to the repository root.
add_test(NAME hi_small_prepare
  COMMAND blz prepare --dataset configs/datasets/hi_small.yaml --out ${CMAKE_CURRENT_BINARY_DIR}/tmp/hi_small.blzg
  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
set_tests_properties(hi_small_prepare PROPERTIES LABELS slow)

if(BLZ_ENABLE_CUDA)
  add_executable(blz_cuda_smoke cuda/smoke.cu)
  add_test(NAME cuda_smoke COMMAND blz_cuda_smoke)
  set_tests_properties(cuda_smoke PROPERTIES LABELS fast)
endif()
