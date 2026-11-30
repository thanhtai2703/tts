"""
Pipeline dữ liệu vi-style-tts.

Được import như package để infer/ và eval/ dùng lại hai hàm dùng chung:
    from pipeline.p5_build import normalize_text   (chuẩn hóa text lúc suy luận
                                                    PHẢI khớp với lúc train)
    from pipeline.stats import prosody_features    (6 đặc trưng prosody)
"""
