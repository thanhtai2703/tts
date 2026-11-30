"""
Cleaner cho Matcha-TTS tiếng Việt — THAY HOÀN TOÀN matcha/text/cleaners.py gốc.

Bản gốc khởi tạo espeak "en-us" ngay khi import (dòng 27), nên chỉ riêng việc `import matcha` đã đòi
libespeak-ng cài trên hệ thống. Dự án này dùng espeak-ng 1.52.0 qua espeakng-loader và chỉ gọi nó ở
vi_frontend.py, không bao giờ trong lúc train.

Filelist đã chứa sẵn IPA (matcha_prep/build_da_giong.py), nên cleaner lúc train chỉ trả nguyên văn.
Lúc suy luận: văn bản -> vi_frontend.text_to_ipa -> ipa_passthrough.
"""


def ipa_passthrough(text):
    return text
