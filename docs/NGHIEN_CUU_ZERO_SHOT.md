# Nghiên cứu: đưa zero-shot của Matcha lai lên trên 80 % giống

_Viết 11/12/2026. Chỉ xét các cách giữ Matcha-TTS làm mô hình duy nhất (nhóm đã chốt 11/12: không chuyển sang F5 hay mô hình
nền khác). Các số "của ta" lấy từ `do_zs_chan_doan/`, `do_zs_tham_chieu/`, `do_zs_h2/` và KE_HOACH mục 3.8._

## 0. Tóm tắt

- **Đích.** Zero-shot ≥ 80 % giống. Trên val_zs (5 người, 125 câu), 80 % ứng với SECS ECAPA 0,746. Web mới (T 1,0, CFG mu_tb)
  đang ở 0,689 (68 %), nên còn thiếu khoảng +0,057. Trên bộ 25 người (val_zs và PAB-U), từ 61 % lên 80 % cần khoảng +0,086.
- **Kết luận chính.** Không có cách nào một mình đủ +0,06. Có ba hướng có bằng chứng công bố, hợp với Matcha và chưa thử:
  1. **Vocoder zero-shot** học trên mel do chính mô hình sinh cho nhiều người train. SC-GlowTTS: +0,020 đến +0,053 SECS
     cho người chưa gặp. Hướng này đã bị loại ở câu 2 của vòng chẩn đoán; tài liệu cho thấy nên mở lại (mục 3.5).
  2. **Loss căn chỉnh giọng khi train** (TLA-SA): ép các lớp giữa của decoder khớp với vector giọng của một mô hình nhận dạng
     người nói có sẵn. Trên LibriTTS (585 giờ, train từ đầu), decoder U-Net dựng từ khối của Matcha tăng +0,028 Sim-WavLM; mức
     tăng còn thấy cả trên một thước đo độc lập (mục 3.4).
  3. **Thêm nhiều người nói**: tác dụng thật nhưng nhỏ, cỡ +0,01 đến +0,045 (mục 3.1).
- **Ước.** Hướng 1 cộng hướng 2 cho khoảng +0,04 đến +0,09, tức val_zs khoảng 77–87 %. Vượt 80 % trên val_zs là có cơ sở,
  nhưng không chắc. Trên bộ 25 người thì nhiều khả năng cần thêm một lần train lại có hướng 3.
- **Tính mới.** Matcha gốc không hỗ trợ zero-shot. Nhưng P-Flow (NVIDIA, 2023) đã làm zero-shot bằng audio mẫu với decoder
  flow matching gần giống Matcha, nên không nên viết "lần đầu có zero-shot trên Matcha". Phần mới có thể bảo vệ là một mô
  hình Matcha lai làm được cả chọn giọng bằng ID lẫn zero-shot bằng audio mẫu, cho tiếng Việt, cùng phân tích chẩn đoán đi kèm
  (mục 6).

## 1. Đích và mức hiện tại

% giống = (SECS cặp − sàn) / (trần − sàn), đo bằng ECAPA. Trần là độ giống giữa hai câu thật của cùng người; sàn là độ giống
với người lạ cùng giới.

| Hệ | val_zs (5 người) SECS | % giống | 25 người SECS | % giống |
|---|---|---|---|---|
| Mô hình nền 400k (T 0,3) | 0,699 | 70 | 0,628 | 55 |
| Web cũ (ct_abc, T 0,3) | 0,677 | 66 | 0,624 | 55 |
| Web mới (ct_abc, T 1,0, CFG mu_tb) | 0,689 | 68 | 0,651 | 61 |
| F5 tiếng Việt, audio mẫu 3 s (mốc, mô hình khác) | 0,780 | 88 | — | — |
| **Đích 80 %** | **0,746** | 80 | khoảng 0,737 | 80 |

_val_zs: trần 0,844, sàn 0,356 (báo cáo mốc tham chiếu 08/12). Trên val_zs, web mới chỉ hơn web cũ +0,012, còn trên 25
người là +0,026._

## 2. Zero-shot hoạt động thế nào, và mô hình của ta nằm ở đâu

Các họ phương pháp chính:

| Họ | Giọng đi vào đâu | Ví dụ |
|---|---|---|
| Vector người nói | Một vector cố định (từ bộ nhận dạng người nói) đưa vào decoder | SC-GlowTTS, YourTTS, bản 22,5M ở mục 3.3 |
| Audio mẫu qua encoder chữ | Mel audio mẫu làm tiền tố của encoder chữ; decoder chỉ thấy đầu ra encoder | **P-Flow**, mô hình của ta |
| Điền khuyết trong ngữ cảnh | Mel audio mẫu nằm ngay trong chuỗi decoder cần sinh | Voicebox, E2, F5, decoder flow matching của CosyVoice |
| Mô hình ngôn ngữ trên mã âm | Mã của audio mẫu làm tiền tố để sinh tiếp | VALL-E, XTTS |

Mô hình của ta thuộc họ thứ hai: audio mẫu 3 s đi qua prenet vào encoder chữ, tạo μ; decoder U-Net (11M) nhận μ cộng vector
ID (hoặc ID rỗng ở zero-shot) và không thấy audio mẫu. Đây đúng là thiết kế của P-Flow, chỉ khác là decoder của P-Flow lớn hơn
(40,7M) và được train nhiều hơn (800k bước × batch 64).

## 3. Những gì quyết định độ giống: bằng chứng

### 3.1. Số người nói và quy mô dữ liệu

- **F5-TTS.** Cùng kiến trúc, bản nhỏ 158M train từ đầu trên 945 giờ chỉ đạt SIM 0,54. Bản base 336M train 95K giờ đạt 0,69
  với cùng cách sinh, 0,76 khi có sway. Với F5 tiếng Việt, độ giống đến từ mô hình gốc 95K giờ; bản 6 000 giờ không giống hơn
  bản 1 000 giờ.
- **YourTTS** (thí nghiệm 3 sang 4): thêm 1 151 giọng tiếng Anh LibriTTS thì SECS của người tiếng Bồ Đào Nha chưa gặp tăng
  từ 0,766 lên 0,798. Nhưng điểm người nghe chấm độ giống không tăng (3,17 so với 3,07, khoảng tin cậy trùng nhau).
- **NVIDIA, P-Flow cho tiếng Ấn Độ** (thử thách LIMMITS 2024): mỗi ngôn ngữ chỉ có 2 người nói, nên họ train chung với
  LibriTTS (tổng 964 giờ, 2 287 người, trong đó 2 273 người tiếng Anh). Kết quả xếp hạng nhất phần zero-shot, điểm độ giống
  do người nghe chấm (SMOS) 3,62. Giọng tiếng Anh giúp được khi ngôn ngữ đích gần như không có người nói nào.
- **Bản 22,5M** (mục 3.3) train trên 531 giờ nhưng có 4 678 người nói, gấp khoảng 9 người mỗi giờ so với PhoAudiobook.
- **Của ta.**
  - Zero-shot của từng người lạ tương quan +0,72 với độ giống của giọng train gần nhất.
  - Ước theo đường phủ giọng: thêm tới 3 000 giọng được +0,03 đến +0,044 SECS (cận trên lạc quan).
  - Lần V (thêm 176 kênh viVoice): +0,001.

### 3.2. Kiến trúc và cỡ mô hình

- P-Flow, cùng họ với ta, trên LibriTTS đạt khoảng 85 % mức giọng thật (0,544 so với 0,64).
- Giọng phổ biến của ta đạt khoảng 84 % trần; giọng lạ chỉ 71 %. Phần thiếu ở giọng phổ biến là do cỡ mô hình.
- Các thử nghiệm đổi kiến trúc của ta (H1, H1 buộc) đều là train tiếp ngắn từ mô hình nền và đều kém. Chưa có kết luận cho
  trường hợp train đủ dài.

### 3.3. Bộ mã hóa giọng có sẵn

- **Bản zero-shot 22,5M** (Chen và cộng sự, 2025):
  - Vector giọng lấy từ ERes2NetV2, một mô hình nhận dạng người nói train trên dữ liệu lớn nhiều miền. Decoder nhận vector này
    qua AdaIN.
  - Tự chưng cất: mô hình thầy sinh dữ liệu cùng lời nhưng khác giọng để dạy mô hình trò tách lời khỏi giọng. SIM tăng dần
    theo tỉ lệ dữ liệu chưng cất, cao nhất 0,73.
  - Kết quả: SIM 0,73, ngang VALL-E (100K giờ, 0,72) trên giọng thu mới của 20 người. CosyVoice đạt 0,84.
- **SC-GlowTTS:** đạt zero-shot tốt chỉ với khoảng 11 người khi dùng bộ mã hóa giọng có sẵn.
- **Của ta:** thử nghiệm B (x-vector) chỉ train tiếp 20k bước, và trong cùng mô hình x-vector không thêm gì (+0,000). Chưa thử
  bộ mã hóa mạnh hơn, train đủ dài.

### 3.4. Loss về giọng khi train

- **TLA-SA** (Li và cộng sự, arXiv 2511.09995):
  - Cách làm: thêm vào loss flow matching một loss phụ. Lấy đầu ra của từng khối transformer trong decoder, trung bình theo
    thời gian, qua một MLP nhỏ, rồi kéo về gần vector giọng (WavLM nhận dạng người nói) của câu đích. Trọng số giữa các lớp đổi
    theo bước thời gian của flow; λ = 0,5. Lúc sinh không tốn thêm gì.
  - LibriTTS (585 giờ), train từ đầu 125k bước:
    - decoder U-Net kiểu CosyVoice 2 (dựng từ khối decoder của Matcha): Sim-WavLM 0,510 lên 0,538, Sim-ERes2Net 0,571 lên
      0,596;
    - decoder kiểu F5: 0,398 lên 0,458 và 0,500 lên 0,571.
  - Mức tăng thấy cả trên ERes2Net, một thước đo không dùng khi train, nên không chỉ là "học tủ" theo thước đo.
  - Ở 100K giờ: +0,022 Sim-WavLM, điểm độ giống do người nghe chấm từ 4,07 lên 4,17, hội tụ nhanh gấp 2,9 lần.
- **DMOSpeech:** tối ưu thẳng độ giống bằng loss nhận dạng người nói, đưa SIM từ 0,55 (thầy) lên 0,69. Nhưng làm ở quy mô
  58K giờ, 450M tham số, và cần chưng cất thành mô hình sinh ít bước. Quá nặng với ta; TLA-SA là bản nhẹ của cùng ý tưởng.
- **YourTTS (loss nhất quán giọng):** +0,005 đến +0,017 SECS, đo bằng chính bộ mã hóa dùng khi train.

### 3.5. Vocoder

- **SC-GlowTTS:** tinh chỉnh HiFi-GAN trên mel do mô hình TTS sinh cho các người nói trong tập train (giữ đúng độ dài, tức mel
  GTA). SECS của 11 người chưa gặp tăng ở cả bốn mô hình: 0,759 lên 0,779, 0,764 lên 0,805, 0,744 lên 0,797, 0,743 lên 0,785.
  Điểm người nghe chấm độ giống cũng tăng theo.
- **Của ta:**
  - Với 5 giọng đích, vocoder GTA (ft050k) thắng A/B 13–1. Phần "giọng máy" chung giảm từ 48 % xuống 17 %.
  - Khử rè 0,02 (cần cho HiFi-GAN universal ở zero-shot) tự nó làm mel thật mất giống: SECS 0,972 xuống 0,914, nét riêng
    97 % xuống 90 %.
  - Câu 2 của vòng chẩn đoán loại hướng này, vì phần "giọng máy" chung còn lại chỉ đáng +0,015. Nhưng phép tính đó chỉ đo phần
    lệch chung cho mọi câu. Nó không tính phần vocoder vẽ lại chi tiết riêng của từng người, cũng không tính phần mất do khử rè.
    SC-GlowTTS cho thấy phần này đáng kể, nên đề xuất mở lại hướng 2 với luật G5 đã có.
  - Thử vocoder ft050k (chỉ học 5 giọng) cho zero-shot thì không giúp; đó là chuyện khác với vocoder học trên hàng trăm người.

### 3.6. Cách sinh

- Của ta: T 1,0 cộng CFG kiểu mu_tb được +0,026 (25 người), +0,012 (val_zs).
- F5: sway sampling (s = −1) tăng SIM từ 0,69 lên 0,75 ở mô hình base, 32 bước. Chưa thử trên mô hình của ta.
- CFG ở bước đầu (từ nhiễu thuần) làm giảm độ giống chỉ khi sinh 2–4 bước. Với 10 bước như ta thì không đáng kể (arXiv
  2611.11179). Không cần sửa.

### 3.7. Độ dài audio mẫu

- VALL-E 2 và Mega-TTS 2 cho thấy độ giống tăng khi audio mẫu dài hơn. Voicebox thì không đổi khi cùng ngôn ngữ (tới 10 s).
- F5 tiếng Việt: 3 s đạt 88 %, ≤ 10 s đạt 98 %.
- Của ta: mô hình học với audio mẫu 3 s. Thử nghiệm C (audio mẫu dài, train tiếp 20k bước) không tăng. Web đã xin người dùng
  thu 5–10 s, nhưng mô hình mới dùng 3 s.

## 4. Các hướng cho Matcha, xếp theo bằng chứng và chi phí

| Hướng | Bằng chứng | Ước Δ SECS | Chi phí | Rủi ro |
|---|---|---|---|---|
| Vocoder zero-shot GTA, bỏ khử rè | SC-GlowTTS +0,02–0,05; ft050k cho 5 giọng | +0,02 đến +0,04 | khoảng 12–16 giờ thuê; không đổi mô hình âm học | thấp |
| Loss căn chỉnh giọng (TLA-SA) | TLA-SA: +0,028 (U-Net), +0,06 (DiT) trên LibriTTS | +0,02 đến +0,05 | train tiếp 50k bước, 2 nhánh có và không loss: khoảng 24 giờ thuê; sau đó tinh chỉnh lại 5 giọng và qua G4 | vừa |
| Sway sampling, thêm số bước | F5 +0,06 (mô hình lớn) | 0 đến +0,02 | không tốn: sinh ở nhà, đo Colab | thấp |
| Thêm người nói (LibriTTS-R, VieSpeaker) | YourTTS +0,032 nhưng người nghe không thấy; đường phủ của ta | +0,01 đến +0,045 | vài ngày | vừa |
| Audio mẫu dài 3–10 s khi train | VALL-E 2, Mega-TTS 2; F5 tiếng Việt 88 lên 98 %; C của ta không tăng | chưa rõ | cần train dài | vừa |
| Bộ mã hóa giọng mạnh vào decoder | bản 22,5M đạt 0,73; B của ta chưa thấy gì | chưa rõ | cần train dài | vừa |
| Decoder lớn hơn | P-Flow 40,7M; phần thiếu ở giọng phổ biến | chưa rõ | train từ đầu | cao |

Đã thử và không nên làm lại: CFG theo khoảng (Z2), vocoder ft050k hay BigVGAN cho zero-shot, trung bình checkpoint (+0,010),
thêm vài trăm giọng (V).

## 5. Lộ trình đề xuất

1. **Một lần thuê, hai thử nghiệm chạy lần lượt** (mỗi thử nghiệm một lệnh train riêng, luật ghi trước khi train):
   - **Z3-A, vocoder zero-shot:**
     - dữ liệu: sinh mel GTA ở chế độ zero-shot (ID rỗng, audio mẫu từ câu khác của cùng người) bằng `ct_abc` cho khoảng 300
       người `train_thu`;
     - train: tinh chỉnh HiFi-GAN universal;
     - đo: không khử rè, so với universal cộng khử rè 0,02;
     - luật G5: SECS +0,02, CER tăng không quá 0,5 điểm.
   - **Z3-B, TLA-SA:**
     - train: hai nhánh từ mô hình nền 400k, 50k bước, EMA. K không có loss mới; S có loss căn chỉnh giọng;
     - người giám sát: vector giọng của wespeaker ResNet34 (đã có sẵn trong máy), để ECAPA và WavLM dùng khi đo vẫn độc lập;
     - luật: S hơn K ít nhất +0,02 (cận dưới > 0), CER không tăng quá 1 điểm, WavLM tăng.
   - Cùng lúc đo thêm sway sampling, vì không tốn gì.
2. **Gộp các phần đạt:** tinh chỉnh lại 5 giọng từ nền mới (công thức `ct_abc`), qua rào G4, rồi đo zero-shot với vocoder
   mới. Nếu đạt 80 % trên val_zs thì dừng.
3. **Nếu vẫn dưới 80 %:** train lại mô hình nền từ đầu, gộp các phần đã đạt cùng nhiều người nói hơn (LibriTTS-R), audio mẫu
   3–10 s, và có thể decoder lớn hơn. Đây là bước tốn nhất (nhiều ngày), chỉ làm khi bước 1 cho thấy hướng đúng.

Mọi phép đo theo đúng quy trình cũ: sinh ở nhà, đo trên Colab, nghe A/B mù trước khi đưa lên web.

## 6. Tính mới cho khóa luận

- **Đã có:**
  - Matcha-TTS gốc chỉ có chọn giọng theo ID (bản VCTK 108 giọng), không có zero-shot.
  - P-Flow (NeurIPS 2023) đã có zero-shot bằng audio mẫu đưa vào encoder chữ, với decoder flow matching.
  - Bản cài đặt P-Flow không chính thức `p0p4k/pflowtts_pytorch` dựng trên mã Matcha.
  - Decoder flow matching của CosyVoice dựng từ khối của Matcha và có zero-shot, nhưng cần một mô hình ngôn ngữ lớn phía trước.
- **Tiếng Việt:**
  - PhoAudiobook (ACL 2025) chỉ đánh giá các mô hình có sẵn (VALL-E, VoiceCraft, XTTS-v2).
  - Adapt-TTS (JCC 2023) dùng vector mel và khử nhiễu bằng diffusion.
  - F5 tiếng Việt và ZipVoice tiếng Việt là bản tinh chỉnh mô hình nền lớn.
  - Theo những nguồn đã tra, chưa thấy công trình tiếng Việt nào đưa zero-shot vào Matcha.
- **Cách viết đề xuất:**
  - "Mở rộng Matcha-TTS theo hướng P-Flow để có zero-shot bằng audio mẫu, kết hợp với chọn giọng bằng ID trong cùng một mô hình
    (bỏ ngẫu nhiên ID, audio mẫu và μ khi train; ID rỗng cho zero-shot), cho tiếng Việt."
  - Kèm phân tích chẩn đoán: người đã gặp và chưa gặp, độ phủ giọng, dấu vết giọng máy.
  - Nếu Z3 đạt thì thêm: loss căn chỉnh giọng và vocoder zero-shot trên Matcha.
  - Trích P-Flow làm nền tảng trực tiếp.

## 7. Nguồn

- P-Flow (NeurIPS 2023): https://proceedings.neurips.cc/paper_files/paper/2023/hash/eb0965da1d2cb3fbbbb8dbbad5fa0bfc-Abstract.html
- P-Flow cho tiếng Ấn Độ, NVIDIA (LIMMITS 2024): https://arxiv.org/abs/2401.13851
- Matcha-TTS: https://arxiv.org/abs/2309.03199
- APTTS (Matcha nhiều giọng theo ID trên VCTK): https://www.isca-archive.org/interspeech_2025/yoon25_interspeech.pdf
- pflowtts_pytorch: https://github.com/p0p4k/pflowtts_pytorch
- F5-TTS: https://arxiv.org/abs/2410.06885
- F5 tiếng Việt: https://huggingface.co/hynt/F5-TTS-Vietnamese-ViVoice, https://github.com/nguyenthienhy/F5-TTS-Vietnamese
- YourTTS: https://arxiv.org/abs/2112.02418
- SC-GlowTTS: https://arxiv.org/abs/2104.05557
- TLA-SA: https://arxiv.org/abs/2511.09995
- DMOSpeech: https://arxiv.org/abs/2410.11097
- Zero-shot TTS nhẹ 22,5M (tự chưng cất): https://arxiv.org/abs/2501.08566
- CFG ở bước nhiễu đầu: https://arxiv.org/abs/2611.11179
- Shallow Flow Matching (có thử trên Matcha): https://arxiv.org/abs/2505.12226
- CosyVoice 2: https://arxiv.org/abs/2412.10117
- Mega-TTS 2: https://arxiv.org/abs/2307.07218
- VALL-E 2: https://arxiv.org/abs/2406.05370
- Voicebox: https://arxiv.org/abs/2306.15687
- Zero-shot TTS for Vietnamese (PhoAudiobook, ACL 2025): https://aclanthology.org/2025.acl-short.81
- Adapt-TTS (JCC 2023): DOI 10.15625/1813-9663/18136
- ZipVoice tiếng Việt: https://huggingface.co/wt5719001/ZipVoice-Vietnamese-2500h
