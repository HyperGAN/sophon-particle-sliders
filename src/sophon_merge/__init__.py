"""Single-file signed unions for native Sophon thinker and acoustic RAW exports."""
from particle_slider_merging.projections import routed_raw_provider

# Historical speech exports keep their original registered implementation.
merge = routed_raw_provider("sophon-v1", (
    "sophon", "sophon_scoped", "sophon_explicit_twogpu", "sophon_speech", "sophon_speech95",
))
