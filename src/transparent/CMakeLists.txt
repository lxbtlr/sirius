target_sources(
  sirius_objects
  PRIVATE fallback_log.cpp
          gpu_plan_validation.cpp
          plan_source_policy.cpp
          replay_admission.cpp
          connection_provenance.cpp
          physical_sirius_execution.cpp
          sirius_optimizer_extension.cpp)
