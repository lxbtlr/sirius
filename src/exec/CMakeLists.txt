target_sources(
  sirius_objects
  PRIVATE batch_stream.cpp stream_session.cpp
          stream_bind_catalog.cpp stream_plan_bindings.cpp
          )  # [upmem-strip] removed sources: streaming_fragment.cpp
