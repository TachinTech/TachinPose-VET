from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class V17Config:
    crop_camera_mode: str = "hand_centered_pinhole_v2"
    multiview_fusion: str = "geometry_cross_attention"
    use_ftl: bool = False
    use_imu: bool = True
    use_emf: bool = True
    use_qn: bool = True
    use_tactile: bool = True
    imu_information: bool = True
    feature_dim: int = 1280
    fusion_dim: int = 256
    attention_heads: int = 8
    epipolar_sigma: float = 0.025
    memory_frames: int = 7
    max_gap_seconds: float = 0.2
    tactile_slots: int = 32
    tactile_encoder: str = "lingbot"
    lingbot_bundle: str = "weights/lingbot"
    lingbot_layout: str = "configs/v17/lingbot_layout.json"
    lingbot_window: int = 8
    lingbot_queries: int = 16
    lingbot_encode_batch: int = 8
    freeze_backbone: bool = True
    heads_fp32: bool = True

    def __post_init__(self):
        if self.tactile_encoder != "lingbot" or not all(
            (self.use_emf, self.use_qn, self.use_tactile, self.use_imu, self.imu_information)
        ):
            raise ValueError("Expected the released multimodal architecture")
        if self.lingbot_window != 8 or self.lingbot_queries < 1 or self.lingbot_encode_batch < 1:
            raise ValueError("LingBot uses T8 offline windows and positive query/chunk counts")
        if self.crop_camera_mode != "hand_centered_pinhole_v2":
            raise ValueError(
                "V17 requires hand-centered crop cameras with source-frame restoration"
            )
        if self.multiview_fusion != "geometry_cross_attention" or self.use_ftl:
            raise ValueError("Expected geometry-aware stereo attention")
        if self.fusion_dim % self.attention_heads or self.memory_frames < 0:
            raise ValueError("Invalid attention or memory dimensions")
        if self.epipolar_sigma <= 0 or self.max_gap_seconds <= 0:
            raise ValueError("Geometry tolerances must be positive")

    def asdict(self):
        return asdict(self)
