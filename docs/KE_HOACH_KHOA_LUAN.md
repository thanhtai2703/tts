# Kế hoạch khóa luận (bản làm lại)

_Lập ngày 1/11/2026. Cập nhật 3/11/2026: giọng địa phương thành phần phụ (mục 4.2). Cập nhật 5/11/2026: mô hình nền lai ID + audio mẫu, huấn luyện trước toàn bộ PhoAudiobook (mục 6). Cập nhật 10/11/2026: xong huấn luyện trước, chấp nhận mô hình nền, kết quả ở Phụ lục C. Cập nhật 19/11/2026: tinh chỉnh vocoder HiFi-GAN cho chất lượng nghe trên web (mục 3.6). Cập nhật 21/11/2026: kế hoạch cải thiện mô hình âm học P1–P5, 2a, 2b, luật quyết định viết trước (mục 3.7). Cập nhật 25/11/2026: bỏ P2 (không phiên âm tiếng nước ngoài bằng luật viết tay), giai đoạn A bỏ câu có từ nước ngoài khỏi số đo, kết quả đo đầu của giai đoạn A (mục 3.7). Cập nhật 26/11/2026: giữ một mô hình cho cả hai chế độ, v2 và 2b trộn PhoAudiobook như `ct_abc`, thêm rào zero-shot (mục 3.7). Cập nhật tối 26/11/2026: zero-shot nghe chỉ đúng giới, thêm đo zero-shot tầng 1 ở máy nhà trước khi thuê (mục 3.7, Z1); kết quả Z1 và luật Z1-3b về train thêm (mục 3.7, Z1). Cập nhật 27/11/2026: Z1-3b đạt, nhóm đồng ý train tiếp mô hình nền tới 400k, kèm `pho_nen_c_moi` và `ct_abc_moi` làm v1 mới; luật dừng sớm Z1-3c (mục 3.7, Z1). Cập nhật 02/12/2026: zero-shot mức 1 chỉ chỉnh lúc sinh, giữ một mô hình cho hai chế độ, luật Z2 viết trước khi đo (mục 3.7, Z2). Cập nhật 03/12/2026: kết quả Z2 (không cách chỉnh lúc sinh nào đạt); đề xuất bước tiến vượt bậc cho zero-shot, chờ nhóm quyết (mục 3.8). Cập nhật 03/12/2026 (chiều): nhóm chọn làm G1 trước
(H1 cùng phần rẻ của H3); mã G1 xong, đã kiểm CPU; luật G1 ghi trước khi đo (mục 3.8.4); lệnh thuê máy ở `THUE_MAY.md` mục 15. Hạn thật: 31/1/2027. Ngày 15/11 trong đề cương chỉ để tham khảo._

Đây là tài liệu duy nhất cho kế hoạch, thiết kế và số liệu của khóa luận. Ngày 4/11/2026, phần còn dùng của các bản cũ
trong `docs/` (đề cương nháp, kế hoạch cải tiến kiến trúc, kế hoạch lần train 2, thu thập dữ liệu, báo cáo tiến độ 20/10) đã
gộp vào đây; các bản đó chuyển sang `_luu_tru/tai_lieu_cu/`. Đề cương đã ký là file PDF trong `docs/`. Lệnh chạy nằm ở
`matcha_prep/THUE_MAY.md`, quy ước dữ liệu ở `matcha_prep/QUY_UOC.md`.

---

## 0. Đọc nhanh

**Đề tài sau khi làm lại:** cải tiến Matcha-TTS cho một hệ thống tổng hợp tiếng nói tiếng Việt nhiều giọng, các giọng được
nhóm theo style (phong cách). Style là cách đọc như truyện, sách nói, tin tức, podcast, hoặc giọng địa phương của các tỉnh.
Mô hình có hai chế độ: **chọn giọng** theo style, và **audio mẫu**: đưa vài giây audio của một người bất kỳ để mô hình đọc
bằng giọng đó (zero-shot).

**Thuật ngữ.** "Audio mẫu" (tiếng Anh: speech prompt) là một đoạn audio ngắn, khoảng 3 s, của giọng cần bắt chước. Đây không
phải đoạn mô tả bằng chữ.

| Trụ | Làm gì | Vì sao |
|---|---|---|
| Mô hình | Mô hình nền lai ID + audio mẫu, hai chế độ (mục 6); sửa ba thành phần A, B, C (mục 3) | Một mô hình phục vụ cả chọn giọng lẫn zero-shot, so sánh được hai chế độ trên cùng trọng số; mỗi sửa đổi nhắm vào một lỗi đo được |
| Dữ liệu | Huấn luyện trước toàn bộ PhoAudiobook. Thêm giọng cho các style cách đọc (truyện, tin tức, podcast). Giọng địa phương là phần phụ: 1–2 giọng để demo | Mỗi style cần ít nhất 2 giọng từ 2 nguồn để khác biệt style không lẫn với kênh thu; giọng địa phương tạo điểm nhấn khi demo |
| Sản phẩm | Web app: chọn style rồi chọn giọng; tải audio mẫu; nghe so sánh hai chế độ | Thứ hội đồng nhìn và nghe được |

**Thứ tự không được đảo:**

1. Giai đoạn 0: chốt nền, xin quyền PhoAudiobook.
2. Giai đoạn 1: viết mô hình lai, dựng dữ liệu nền, chạy thử nhỏ (Cổng 1).
3. Giai đoạn 2: huấn luyện trước mô hình lai; song song viết A, B, C và thu dữ liệu (Cổng 2).
4. Giai đoạn 3: tinh chỉnh, thí nghiệm A, B, C ở hai chế độ, so sánh hai chế độ (Cổng 3), mô hình cuối.
5. Giai đoạn 4: web app và khảo sát nghe.
6. Giai đoạn 5: hoàn thiện báo cáo.

Huấn luyện trước là lần chạy dài và tốn nhất, nên chỉ chạy sau khi lần chạy thử nhỏ đạt Cổng 1. A, B, C không cần có trong
huấn luyện trước: A và C gắn vào khi tinh chỉnh, phần train của B đã nằm sẵn trong mô hình nền (mục 6.1). Chi tiết từng giai
đoạn ở mục 8.

**"Làm lại từ đầu" trong tài liệu này nghĩa là lập lại kế hoạch và mục tiêu, không xóa thành quả cũ.**

| Giữ nguyên | Làm lại |
|---|---|
| Quy trình dữ liệu 8 bước, dữ liệu 6 giọng | Đề cương: câu hỏi, phạm vi, tiêu chí đạt, lịch |
| `danh_gia.py`, `synth_checkpoints.py`, demo Gradio | Kiến trúc mô hình: mô hình nền lai |
| Quy ước bảng ký hiệu, mel stats, ID đã cấp | Huấn luyện trước toàn bộ PhoAudiobook rồi tinh chỉnh |
| v1, v2, v2b chỉ còn là mốc lịch sử, không làm điểm xuất phát | Toàn bộ số liệu chính thức, đo trên tập test |

---

## 1. Hiện trạng

### 1.1. Số liệu đang có

Từ 10/11/2026, điểm xuất phát là mô hình nền lai `pho_nen_step=199999.ckpt`; số liệu của nó ở Phụ lục C. Bảng dưới là mốc
lịch sử.

Mô hình v2b trên 232 câu val. Đây chưa phải số chính thức vì tập test chưa được kiểm tay.

| Chỉ số | Audio thật | Mel thật qua HiFi-GAN | v2b |
|---|---|---|---|
| CER | 3,6 % | 3,9 % | 5,4 % |
| Giống tâm giọng (SECS tâm) | 0,868 | 0,854 | 0,773 |
| Nhận dạng đúng giọng | 100 % | 100 % | 100 % |
| Độ dài sinh/thật | | 1,00 | 0,81 |
| Số khoảng ngừng sinh/thật | | 1,00 | 0,77 |
| RTF (V100, gồm vocoder) | | | 0,017 |

SECS tâm là độ giống giữa câu sinh và tâm giọng dựng từ 30 clip train. Mốc 0,973 trong báo cáo tiến độ (Phụ lục A) là so trên cùng một
câu, nên không phải trần công bằng. Từ nay dùng 0,868 làm mức tham chiếu.

### 1.2. Bốn lỗi đo được

| Lỗi | Bằng chứng |
|---|---|
| Giọng chưa đủ giống | 0,773 so với 0,868. Mức giảm không tỉ lệ với lượng dữ liệu: anh_khoi (2,24 giờ) giảm 0,05; hong_nhung (5,45 giờ) giảm 0,10; thuyminh (0,84 giờ) giảm 0,17 |
| Rõ và giống giọng đang đánh đổi nhau | Bảng dưới |
| Câu ngắn, thiếu ngừng | Độ dài 0,81; số khoảng ngừng 0,77; phần có tiếng nhanh hơn người thật 6–23 % |
| Dữ liệu trùng phong cách với kênh thu | Podcast có 1 giọng; 2 giọng tin tức cùng một kênh, 50 video chung |

Đánh đổi theo temperature (v2 mốc 149, 30 câu val; mẫu nhỏ nên chỉ là dấu hiệu):

| Temperature | CER | SECS tâm |
|---|---|---|
| 0,3 (demo đang dùng) | 6,1 % | 0,730 |
| 0,667 | 8,6 % | 0,759 |
| 1,0 | 16,5 % | 0,784 |

### 1.3. Việc tồn

- 120 câu test chưa kiểm tay: `data/_nghe/test_sach/kiem_tra_test_sach.csv` trống cột `ket_qua`.
- Chưa đo trên tập test: TN4–TN6 của `THUE_MAY.md` mục 7.
- `speakers.tsv` trống cột `length_scale`, nên demo đọc nhanh hơn người thật.
- UTMOS có trong `danh_gia.py` nhưng chưa chạy. Chưa có bộ đo thanh điệu. Chưa có khảo sát nghe.
- Chưa có mô hình đối chứng từ hệ thống khác. Trong `docs/` chưa có file báo cáo hay slide.

---

## 2. Câu hỏi nghiên cứu và đóng góp

### 2.1. Năm câu hỏi

Sáu câu cũ gộp thành năm, câu nào cũng nối với một đóng góp. Câu nào đo được ở cả hai chế độ thì đo cả hai.

| Mã | Câu hỏi | Câu cũ |
|---|---|---|
| RQ1 | Mỗi thay đổi trong Matcha (A, B, C) sửa được lỗi nào, bao nhiêu, so với Matcha gốc trên cùng dữ liệu, ở cả chế độ chọn giọng lẫn chế độ audio mẫu? Câu ngắn đi do sai lệch hệ thống hay do mô hình không biểu diễn được biến thiên? | 5 |
| RQ2 | Thanh điệu có giữ đúng không, theo từng giọng, style và chế độ? | 4 |
| RQ3 | Khác biệt giữa các style là thật (nhịp đọc, phát âm, thanh điệu), hay do giới tính và kênh thu? Phong cách đọc nằm ở ID đã học hay đi theo audio mẫu? | 6 |
| RQ4 | Chọn giọng và audio mẫu khác nhau thế nào? (a) Với giọng đã học: chỉ ID, chỉ audio mẫu, hay cả hai giữ âm sắc, độ rõ, phong cách tốt hơn? (b) Với giọng mới: cần bao nhiêu phút dữ liệu tinh chỉnh để vượt zero-shot từ 3 s audio mẫu, và giọng cũ có suy giảm không? | 1, 2 |
| RQ5 | Quy trình dữ liệu giữ được gì của nguồn gốc? Bộ lọc hai ASR có thiên vị giọng nhẹ không? | 3 |

Trọng tâm là RQ1, RQ3, RQ4. RQ2 là phần riêng của tiếng Việt. RQ5 là phần hệ thống.

### 2.2. Đóng góp dự kiến

1. Mô hình nền lai ID + audio mẫu trên Matcha-TTS cho tiếng Việt: một lần huấn luyện cho hai chế độ (chọn giọng, zero-shot),
   và phép so sánh hai chế độ trên cùng trọng số.
2. Ba thành phần được sửa (A, B, C), mỗi thành phần có đối chứng, đo ở cả hai chế độ. C là bộ độ dài xác suất nhận thông tin
   từ audio mẫu, nhắm vào đúng hạn chế mà P-Flow [28] tự nêu.
3. Bộ đo thanh điệu dùng lại được cho TTS tiếng Việt, và kết quả thanh điệu theo style và chế độ.
4. Bằng chứng về nguồn gốc khác biệt giữa các style, có kiểm soát kênh thu.
5. Quy trình dữ liệu, bộ giọng theo style (kèm 1–2 giọng địa phương có sự đồng ý của người đọc), mô hình và ứng dụng.

Câu viết trong báo cáo: *"Nhóm xây dựng một mô hình Matcha-TTS lai cho tiếng Việt, vừa chọn giọng theo phong cách vừa đọc được
giọng mới từ 3 giây audio mẫu, cải tiến ba thành phần nhắm vào lỗi đo được, và chứng minh bằng so sánh có đối chứng trên cùng
tập test."*

### 2.3. Sửa đề cương

| Mục | Sửa |
|---|---|
| Tên đề tài | Giữ nguyên. "Theo phong cách" vẫn đúng vì style nay gồm cả giọng địa phương; chỉ cần định nghĩa rõ trong đề cương |
| Lý do chọn đề tài | Thêm trích dẫn cho các nhận định về TTS tiếng Việt; có bảng tổng quan nghiên cứu trong nước |
| Mục tiêu | Mục 2: mỗi style cách đọc có ít nhất 2 giọng từ ít nhất 2 nguồn; thêm 1–2 giọng địa phương làm phần phụ cho demo; ghi giới tính, vùng miền, cách đọc. Mục 3: mô hình lai hai chế độ, huấn luyện trước toàn bộ PhoAudiobook. Mục 4: mở rộng thành cải tiến ba thành phần. Thêm tiêu chí đạt ở mục 5.4 |
| Câu hỏi, đóng góp | Thay bằng mục 2.1 và 2.2 |
| Phạm vi | Trong: giọng đã có, giọng thêm từ ít dữ liệu, zero-shot từ 3 s audio mẫu (chế độ audio mẫu), 1–2 giọng địa phương cho demo, áp nhịp đọc của style này cho giọng khác. Ngoài: phủ nhiều tỉnh, tự chuyển văn bản phổ thông sang từ địa phương, điều khiển cảm xúc, ghép tự do âm sắc của người này với cách đọc của người khác, streaming |
| Phương pháp | Mô tả đúng quy trình đang dùng (Demucs, Whisper-large-v3, gán giọng ECAPA, đối chiếu PhoWhisper) thay cho pyannote. Bỏ tinh chỉnh vocoder vì đã có số liệu cho thấy không cần. Thêm huấn luyện trước toàn bộ PhoAudiobook bằng mô hình lai ID + audio mẫu (mục 6) |
| Đánh giá | MOS ít nhất 15–20 người. Thêm CMOS cho so sánh độ dài và bài nghe của người cùng vùng. Thêm đánh giá zero-shot trên người chưa gặp: SECS theo giao thức VALL-E, SMOS, so với viXTTS và F5-TTS tiếng Việt |
| Tài liệu | Trích Glow-TTS và VITS trong thân bài (có trong danh mục nhưng chưa được trích). Thêm PhoAudiobook, ViMD, Demucs, Whisper, SUS, nPVI, P-Flow, VALL-E, WavLM |
| Đạo đức | Đưa lại tuyên bố của bản nháp: nhãn giọng ẩn danh, không phát hành dữ liệu và mô hình của giọng người thật khi chưa được phép. Thêm quy trình đồng ý cho dữ liệu tự thu và cho kênh internet đã xin phép |
| Kế hoạch | Thay bằng mục 8 |

---

## 3. Trụ 1: cải tiến mô hình

### 3.1. Đối chứng là gì

Đối chứng là chính Matcha do nhóm train: cùng dữ liệu, cùng điểm khởi tạo, cùng số bước, cùng seed, cùng tập test, cùng
tham số sinh. Bản thử chỉ khác đúng một thành phần. Từ nay điểm khởi tạo chung là mô hình nền lai (mục 6); đối chứng là bản
tinh chỉnh từ mô hình nền mà không đổi gì.

So sánh hai chế độ (RQ4) cũng theo nguyên tắc này: cùng trọng số, cùng câu, cùng người nói, chỉ khác cách đưa giọng vào (chỉ
ID, chỉ audio mẫu, hay cả hai).

Phải làm vậy vì v2b tốt hơn v2 chủ yếu do train thêm 50 epoch: cả các giọng không được thêm dữ liệu cũng tốt lên. Nếu gắn
module mới rồi train thêm mà không có đối chứng, cái lợi của việc train thêm sẽ bị tính nhầm cho module.

### 3.2. Ba sửa đổi chính

Mọi sửa đổi đặt sau cờ cấu hình, mặc định tắt. Tắt hết phải cho kết quả y hệt mô hình nền. Mã mới đặt trong
`matcha_prep/matcha_overlay/` để `setup_rental.sh` chép đè lên bản clone như hiện nay. Cả ba gắn vào khi tinh chỉnh từ mô
hình nền, không cần huấn luyện trước lại.

**A. Đưa giọng vào mọi khối decoder**

- Hiện trạng: giọng chỉ được ghép một lần ở đầu vào U-Net (`decoder.py:384-388`), còn thời gian đi vào mọi khối resnet
  (`decoder.py:58`). Ở chế độ audio mẫu, decoder chỉ nhận giọng gián tiếp qua `mu`.
- Sửa: vector giọng gồm embedding ID 64 chiều (hàng ID rỗng khi không có ID) ghép với trung bình đầu ra encoder trên đoạn
  audio mẫu (256 chiều: 192 kênh encoder cộng 64 của ID đã ghép vào trước encoder; bằng 0 khi không có audio mẫu). Một MLP
  nhỏ (320 → 256 → 1024, khoảng 0,35 triệu tham số) chiếu vector này lên 1024 chiều của time embedding, rồi cộng vào `t`
  sau `decoder.py:382`, trước khi `spks` bị lặp theo thời gian.
- Khi train, vector giọng theo đúng các quyết định bỏ của mô hình nền. Thêm một quy tắc: bỏ `mu` thì phần audio mẫu của
  vector cũng bằng 0 (decoder không nhận gì từ encoder). Nhờ vậy nhánh không điều kiện của B vẫn có mặt khi train: `giong`
  (ID rỗng, không audio mẫu: 10 % mẫu) và `tat_ca` (thêm `mu` = 0: 5 % mẫu) đều dùng vector `[ID rỗng ; 0]`.
- Cơ sở: bài TLA-SA [29] cho thấy trong TTS zero-shot dùng flow matching, thông tin giọng phân bố không đều qua các lớp và
  các bước thời gian.
- **Bẫy:** `Decoder.__init__` gọi `initialize_weights()` ở dòng 315 và hàm này khởi tạo lại mọi lớp `Linear`. Phải khởi tạo 0
  lớp cuối của MLP **sau** lời gọi đó, nếu không mô hình sẽ không còn bắt đầu y hệt mô hình nền.
- File: `decoder.py`, `flow_matching.py` (truyền vector giọng), `matcha_tts.py`, config.

**B. Classifier-free guidance (CFG)**

- Hiện trạng: mỗi bước giải ODE chỉ có một dự đoán (`flow_matching.py:77`). Temperature là núm duy nhất, và nó đánh đổi độ
  rõ lấy độ giống giọng.
- Khi train: đã nằm sẵn trong mô hình nền (mục 6.1). ID và audio mẫu bị bỏ ngẫu nhiên, nên khoảng 10 % mẫu không có thông
  tin giọng; `mu` bị thay bằng 0 với xác suất 0,1. Các bản tinh chỉnh giữ đúng các tỉ lệ này.
- Khi sinh: `v = v_không_điều_kiện + w (v_có_điều_kiện − v_không_điều_kiện)`. Mỗi bước gọi decoder hai lần, nên thời gian
  của decoder tăng gấp đôi.
- Thử ba cách tính nhánh không điều kiện: bỏ cả `mu` lẫn thông tin giọng; chỉ bỏ thông tin giọng (ID và audio mẫu); và cách
  của P-Flow [28], không cần train: thay `mu` bằng trung bình của nó theo thời gian. P-Flow báo cách này giảm WER từ 3,7 xuống
  2,6 % và tăng SECS từ 0,492 lên 0,544 (γ = 1 của P-Flow ứng với `w = 2` ở công thức trên). Tài liệu [11] cảnh báo cách chỉ
  ép giọng có thể hại độ chính xác văn bản.
- Quét trên val, ở cả hai chế độ: `w` ∈ {1; 1,5; 2; 3; 4} nhân temperature ∈ {0,3; 0,667; 1,0}. `w = 1` phải cho kết quả y
  hệt khi tắt CFG (kiểm thử 7 đã xác nhận). Nghe thử trên mô hình nền: `w` = 3–4 rõ nhất ở zero-shot (Phụ lục C.7).
- File: `flow_matching.py`, `matcha_tts.py`, `tools_vi/synth_checkpoints.py`, `tools_vi/app.py`.
- **Bẫy:** `synthesise_rounded` trong `synth_checkpoints.py` và `app.py` chép lại logic sinh của Matcha. Mọi tham số mới phải
  thêm ở cả ba nơi.

**C. Bộ độ dài flow matching**

- Hiện trạng: bộ độ dài học MSE trên log (`text_encoder.py:70`, `matcha_tts.py:203`), nên dự đoán gần trung vị. Nếu sai số
  log có độ lệch chuẩn σ thì độ dài bị nhân với exp(−σ²/2). Chỉ cần σ ≈ 0,65 là đủ giải thích 0,81. Cần đo σ trên val để
  xác nhận.
- Sửa: thay `proj_w` bằng `FlowDurationPredictor`, một `BASECFM` với `n_feats = 1` sinh log độ dài từng token. Estimator là
  khối conv 1D cỡ `DurationPredictor`, nhận `[z_t, h]` với `h = detach(x)` là đầu ra encoder đã ghép embedding giọng; bước
  thời gian `t` qua embedding sin và MLP, cộng vào đặc trưng ẩn. Mục tiêu vẫn là `logw_` từ MAS, giữ miền log để chỉ khác bản
  gốc ở tính xác suất. Loss OT-CFM của `BASECFM.compute_loss` trên từng token có mask thay cho `duration_loss`; trọng số loss
  là tham số cấu hình.
- Trong mô hình lai, `h` đã mang thông tin từ audio mẫu nhờ attention, nên nhịp có thể đi theo audio mẫu. P-Flow [28] tự nêu
  khả năng zero-shot của bộ độ dài còn hạn chế, nên đây là chỗ C có tính mới rõ nhất.
- Cách train: bộ độ dài bị tách gradient (`text_encoder.py:407`), nên train được trên mô hình nền đóng băng
  (`model.do_dai.chi_train`: chỉ bộ flow cần gradient, không chạy decoder và prior loss), trên đúng dữ liệu huấn luyện trước.
  Độ dài đích lấy bằng MAS ngay lúc train, từ chính mô hình nền đóng băng, với audio mẫu cắt ngẫu nhiên, bỏ ID và audio mẫu,
  dropout y như lúc bộ tất định học. Hai bộ học trên cùng dữ liệu và cùng điều kiện, nên so sánh công bằng. Đổi so với dự
  kiến ban đầu: không trích độ dài trước bằng `get_durations_from_trained_model.py`. MAS vốn chạy ở mọi bước train của mô
  hình nền, còn trích trước với một audio mẫu cố định lại khác điều kiện bộ tất định đã học.
- Khi sinh: giải Euler (`model.do_dai.so_buoc`, mặc định 10) từ nhiễu nhân `model.do_dai.temperature` (mặc định 1, tức đúng
  phân bố đã học), rồi `exp` và làm tròn tích lũy như cũ. Lúc sinh ghi đè được bằng `--dur-so-buoc`, `--dur-temperature`,
  và thanh "Temperature độ dài" trên app. Hai tham số chỉnh trên val. Mỗi lần sinh cho một nhịp hơi khác, phần ứng dụng dùng
  được đặc tính này.
- File: `duration_flow.py` (mới: `DurationEstimator`, `FlowDurationPredictor`; lớp chiếu cuối khởi tạo 0 nên lúc chưa train
  độ dài lấy mẫu quanh 1 khung, không nổ); `text_encoder.py` (`proj_w_flow` thay `proj_w`, encoder trả `h` thay cho
  `logw`); `matcha_tts.py` (khối `model.do_dai`, loss theo loại, `du_doan_logw` khi sinh, `chi_train`);
  `baselightningmodule.py` (log `dur_flow_loss`; optimizer chỉ nhận tensor cần gradient); `tools_vi/init_weights.py` (bỏ
  bộ tất định khi nạp mô hình nền), công cụ sinh, app. Cờ đặt trong khối `model.do_dai` của `configs/model/matcha.yaml` như A
  và nhánh audio mẫu, thay cho `duration_predictor_params.type` dự kiến ban đầu.
- Nếu không đạt: xem khoảng cách tới oracle (mức 6 bên dưới), độ biến thiên độ dài so với thật, quét `dur_temperature` trên
  val. Kết luận có thể là độ dài không phải nút thắt, hoặc dữ liệu chưa đủ để học phân bố.

**Sáu mức so sánh cho RQ1.** Bốn mức đầu không cần train lại.

| Mức | Cách làm | Sẵn có? |
|---|---|---|
| 1. Tất định, làm tròn tích lũy | Như mô hình nền | Có |
| 2. Tất định, `ceil` của Matcha gốc | `--durations ceil` | Có |
| 3. `length_scale` theo giọng | `--length-scale-theo-giong` | Có, cần điền số |
| 4. Hiệu chỉnh log-normal exp(μ + σ²/2) | σ ước lượng trên val theo loại token | Cần viết |
| 5. Flow matching | Sửa đổi C | Cần viết |
| 6. Oracle: độ dài MAS từ audio thật | Mức trần | Cần viết |

Nếu mức 5 chỉ ngang mức 3–4 về tổng độ dài nhưng hơn về phân bố khoảng ngừng và điểm nghe, lợi ích nằm ở mô hình hóa phân bố
chứ không ở bù lệch. `ceil` cộng khoảng 0,5 khung mỗi token, nên nhiều khả năng bản gốc vô tình che lỗi rút ngắn. Nếu đo
xác nhận được thì đây là một phát hiện đáng viết.

### 3.3. Hai sửa đổi phụ

| Mã | Sửa | Khi nào làm |
|---|---|---|
| E | EMA: trung bình trọng số khi train; một lần train lưu được cả hai bộ | Nếu còn sức. Không mới, nhưng rẻ |
| V | Embedding giọng = phần riêng của giọng + phần chung của style | Cân nhắc ở Cổng 3. Đây là câu trả lời trực tiếp cho "style nằm ở đâu trong mô hình" |

Không làm: bộ dự đoán cao độ, tinh chỉnh vocoder, điều khiển cảm xúc. Embedding thanh theo âm tiết chỉ làm nếu bộ đo thanh
cho thấy mô hình sai thanh nhiều hơn audio thật. Khi đó: tách âm tiết theo khoảng trắng của IPA, gán mã thanh 0–6 cho mọi token
của âm tiết (0 là không thanh, dấu câu, blank), `Embedding(7, n_channels)` khởi tạo 0 cộng vào embedding ký hiệu trước prenet,
và kiểm bộ tách bằng cách đối chiếu với dấu chữ viết.

### 3.4. Thí nghiệm

Mọi bản tinh chỉnh từ mô hình nền lai (mục 6) trên dữ liệu dự án trộn một phần cố định của PhoAudiobook (để nhánh audio mẫu
không quên), cùng số bước, cùng seed, cùng tỉ lệ bỏ ID và audio mẫu.

**Chốt 11/11/2026 (rút gọn):**
- Dữ liệu `data/ct`: train 5 giọng dự án × 2 (2 × 18,3 giờ) cộng `train_thu.txt` (8 phút × 710 người, 86,8 giờ), dự án
  khoảng 30 % số giờ.
- Ba bản theo bậc thang, mỗi bậc thêm đúng một sửa đổi: `ct_doi_chung` → `ct_a` (+A) → `ct_abc` (+C). B là CFG lúc sinh, đo
  trên `ct_doi_chung` và `ct_abc`.
- Bỏ bản chỉ có C. Tác dụng riêng của C đo trên mô hình nền đóng băng (`pho_nen_c`, 50 000 bước, so với mô hình nền). Trong
  tinh chỉnh, C đo bằng `ct_abc` so với `ct_a`.
- Số bước: 20 000. Nếu `ct_abc` ở 19 999 không hơn 9 999, hai bản còn lại train 10 000 bước và cả ba so ở 9 999 (lr cố
  định nên hai cách cho cùng mốc).
- Lệnh: `matcha_prep/THUE_MAY.md` 11.6–11.7.

Mỗi bản đo ở hai chế độ:

- Chọn giọng (ID + audio mẫu cố định của giọng) trên 200 câu val của 5 giọng dự án (40 câu mỗi giọng). thuyminh tạm bỏ
  khỏi giọng mục tiêu từ 11/11/2026 (bổ sung sau): không có trong dữ liệu tinh chỉnh lẫn val; trước đó val là 232 câu.
- Audio mẫu trên người chưa gặp: val PhoAudiobook (5 người) khi chọn, PAB-U (20 người) khi báo cáo. Audio mẫu 3 s lấy từ một
  câu khác của cùng người.

| So sánh | Chỉ khác | Kỳ vọng tốt lên | Không được xấu đi |
|---|---|---|---|
| `ct_a` so `ct_doi_chung` | A: giọng vào mọi khối | SECS tâm | CER |
| `_cfg3` so không CFG (trên `ct_doi_chung`, `ct_abc`) | B: CFG | SECS tâm, CER | Méo tiếng, tốc độ |
| `ct_abc` so `ct_a`; `pho_nen_c` so mô hình nền | C: bộ độ dài flow matching | Độ dài, khoảng ngừng | CER, SECS tâm |
| `ct_abc` + CFG so `ct_doi_chung` | Gộp | Các lợi ích cộng dồn | Toàn bộ |

Tiêu chí đạt (đề xuất, chốt trước khi chạy). So theo cặp câu trên 200 câu val bằng Wilcoxon, hiệu chỉnh Holm:

- **A đạt:** SECS tâm tăng ít nhất 0,02 và CER không tăng quá 0,3 điểm.
- **B đạt:** tại `w` tốt nhất, CER giảm ít nhất 0,5 điểm hoặc SECS tâm tăng ít nhất 0,02, chỉ số còn lại không xấu đi, và
  nghe 20 câu không thấy méo tiếng.
- **C đạt:** độ dài trong 0,95–1,05 với `length_scale = 1`, số khoảng ngừng ít nhất 0,90, CER không tăng quá 0,3 điểm.

Ở chế độ audio mẫu dùng cùng ngưỡng, nhưng thay SECS tâm bằng SECS-WavLM (mục 5.2). Một sửa đổi đạt khi đạt ở ít nhất một
chế độ và không xấu đi ở chế độ còn lại.

Bảng kết quả sẽ điền, một bảng cho mỗi chế độ:

| Chỉ số | Đối chứng | Đối chứng + B | A | A+C | A+B+C |
|---|---|---|---|---|---|
| CER sinh trừ CER thật | | | | | |
| SECS tâm hoặc SECS-WavLM | | | | | |
| Độ dài sinh/thật | | | | | |
| Số khoảng ngừng sinh/thật | | | | | |
| RTF | | | | | |

### 3.5. Việc mã nguồn phải làm trước khi chạy

Phần này cho A, B, C. Mã của mô hình nền lai ở mục 6.4.

1. Mở rộng `tools_vi/init_weights.py`. Bản hiện tại nạp `strict=True`, nên A và C sẽ dừng ngay vì lệch khóa. Cần danh sách
   khóa được phép thiếu và được phép thừa; mọi khóa khác vẫn phải khớp.
2. Kiểm thử trên CPU:
   - Tắt hết cờ: mel y hệt Matcha gốc với cùng seed.
   - Bật A, nạp mô hình nền: mel y hệt mô hình nền (kiểm tra khởi tạo 0).
   - Bật B với `w = 1`: mel y hệt khi tắt.
   - Mỗi cấu hình chỉ báo thiếu hoặc thừa đúng các khóa dự kiến.
3. Chạy thử vài trăm bước trên máy thuê: loss giảm, không NaN.

### 3.6. Tinh chỉnh vocoder HiFi-GAN (chất lượng nghe cho web)

_Thêm 19/11/2026. Lệnh chạy: `matcha_prep/THUE_MAY.md` mục 12._

**Vì sao.** Ngày 18/11, đợt chốt cấu hình suy luận cho web (val 200 câu, v1 = `ct_abc_step=019999`) thấy mọi nút suy luận
(temperature, DUR_T, số bước ODE, CFG) đều không giúp. Riêng khử rè 0,02 của HiFi-GAN làm đọc sai nhiều hơn (lỗi mới +1,51
điểm [+0,69; +2,32]); trên mel thật, nó còn hạ SECS từ 0,973 xuống 0,897. Nhưng khi nghe mù A/B ngày 19/11 (15 cặp), demo
có khử rè 0,02 thắng 12, thua 0, hòa 3 (kiểm định dấu p ≈ 0,0005); bản không khử rè bị đánh dấu rè ở 14/15 cặp, demo ở 5/15.
Vậy tiếng rè là lỗi nghe nặng nhất. Rè đã có ngay khi đưa mel **thật** qua HiFi-GAN universal (người nghe xác nhận
18/11), tức lỗi nằm ở vocoder: bản universal train trên tiếng Anh, chưa từng gặp các giọng này và chưa từng gặp loại mel
Matcha sinh ra (mượt hơn mel thật). Khử rè chỉ trừ một phổ cố định, nên che được một phần nhưng gọt cả tiếng nói. Cũng
vì vậy UTMOS lại khớp với tai (khử rè 0,02: +0,08), còn ASR thì không.

**Cách làm.** Tinh chỉnh HiFi-GAN trên mel khớp nhịp (GTA), như cách HiFi-GAN gốc tinh chỉnh cho Tacotron 2 (`LJ_FT_T2`):

- Mel GTA: v1 sinh mel với độ dài từng âm vị lấy từ MAS trên mel thật (đúng cách căn chỉnh lúc train). Mel sinh ra vì thế
  dài bằng mel thật và thẳng hàng từng khung với audio thật. Bộ giải mã chạy y như trên web: T 0,3, 10 bước, ID + audio mẫu
  cố định của giọng (`speakers_demo_ct.tsv`). Dữ liệu: 5 giọng web, 5 898 câu train (18,3 giờ), 200 câu val.
- Khởi tạo từ HiFi-GAN V1 universal (bộ sinh `hifigan_univ_v1`, bộ phân biệt `do_02500000` cùng lần train 2,5 triệu bước).
  Loss như bản gốc: mel L1 × 45, feature matching, adversarial (MPD + MSD). AdamW (0,8; 0,99), lr 1e-4 giảm 0,999 mỗi epoch,
  batch 16, đoạn 8 192 mẫu, 100 000 bước (khoảng 270 epoch), lưu mỗi 5 000 bước.
- Không đụng tới Matcha: chỉ thay vocoder, nên mọi số đo của v1 về nội dung (CER do mô hình âm học, nhịp, ngừng) giữ nguyên ý
  nghĩa.

**Đo.** Sinh mel suy luận cho 200 câu val **một lần** (cấu hình demo), rồi cho mọi vocoder đọc đúng các mel đó: khác biệt
giữa các bản chỉ do vocoder, không lẫn độ dao động do Matcha lấy mẫu ngẫu nhiên (lần chốt 18/11 cho thấy chạy lại cùng
cấu hình, lỗi mới mỗi giọng lệch 0,5–1,7 điểm). So: universal + khử rè 0,02 (demo hiện tại), universal + 0,00025, bản tinh
chỉnh ở 25k / 50k / 75k / 100k bước (không khử rè, tức 0,00025), và mel thật qua từng vocoder (trần). Chỉ số của
`do_de_cuong.py`: CER, SECS, UTMOS, F0.

**Luật quyết định (viết trước khi có kết quả).**

1. Chọn mốc: UTMOS cao nhất trong các mốc có CER không cao hơn universal + 0,00025 quá 0,5 điểm. Hòa thì lấy mốc sớm hơn.
2. Nghe mù A/B 15 cặp (3 câu mỗi giọng): mốc đã chọn, không khử rè, so với demo hiện tại. **Áp dụng cho web** khi bản mới
   thắng nhiều hơn thua **và** không bị đánh dấu rè nhiều hơn (như luật 18/11).
3. Bản mới vẫn bị đánh dấu rè ở từ 5/15 cặp trở lên: nghe thêm bản mới + khử rè 0,005 trước khi kết luận.
4. Chế độ zero-shot (audio mẫu của người lạ) giữ HiFi-GAN universal: bản tinh chỉnh chỉ học 5 giọng. App nạp cả hai.

**Rủi ro.** Vocoder học theo audio thật của dự án, nên trần chất lượng là chính các bản thu (YouTube, băng thông 8,4–11 kHz,
đã qua Demucs): không thể hay hơn audio gốc. Bộ phân biệt không tải được thì khởi tạo ngẫu nhiên, 2 000 bước đầu chỉ train
bộ phân biệt. GAN lệch hướng (méo, kim loại) thì thấy được qua mẫu nghe mỗi 5 000 bước và mel L1 trên val, nên dừng sớm được.

**Cho báo cáo (tùy chọn, nếu còn giờ máy).** Đối chứng tinh chỉnh trên mel thật (`--nguon-mel that`), cùng số bước: cho thấy
phần cải thiện do học mel của Matcha, so với phần do làm quen giọng. _(Lần thuê 19/11 không chạy.)_

**Kết quả (19/11/2026; RTX 3090, 2,4–2,7 bước/s).** Dừng tay ở bước 62 098: mel L1 trên val đi từ 0,734 (bước 0) xuống quanh
0,69–0,70 từ khoảng bước 15k rồi đi ngang, nên không chạy tới 100k. File: `runs/hifigan_ft/` (bộ sinh mỗi 5k bước, bộ phân
biệt 60 000 và 62 098), số đo `do_vocoder/so_vocoder/de_cuong/bao_cao.md`.

| ID + audio mẫu, val 200 câu | CER % | SECS | UTMOS | F0-RMSE | Phân loại PC % |
|---|---|---|---|---|---|
| universal + 0,00025 | 3,8 ± 0,5 | 0,710 | 2,36 | 2,18 | 88,5 |
| universal + 0,02 (demo cũ) | 4,6 ± 0,6 | 0,718 | 2,45 | 2,19 | 87,5 |
| tinh chỉnh 25k | 4,7 ± 0,5 | 0,811 | 2,08 | 2,32 | 85,5 |
| **tinh chỉnh 50k** | **4,2 ± 0,5** | **0,811** | **2,20** | **2,25** | **87,0** |
| tinh chỉnh 62k (cuối) | 4,4 ± 0,5 | 0,817 | 2,22 | 2,21 | 88,0 |

- Luật 1: ngưỡng CER 3,8 + 0,5 = 4,3. Chỉ 50k đạt (62k vượt 0,1, trong mức nhiễu nhưng giữ đúng luật) → chọn **50k**.
- Bản tinh chỉnh làm giọng giống người thật hơn rõ rệt: SECS +0,09 so với demo, tăng ở cả 5 giọng (hong_nhung 0,662 → 0,824,
  news_02 0,719 → 0,812, news_01 0,747 → 0,826, anh_khoi 0,800 → 0,867, manh_tuan 0,662 → 0,724). Nhịp, ngừng, phong cách
  không đổi (vocoder không đụng tới nhịp). UTMOS lại thấp hơn demo (2,20 so với 2,45).
- Mel thật qua bản tinh chỉnh kém hơn qua universal (SECS 0,973 → 0,84; UTMOS 2,13 → 1,54; CER 3,7 → 5,0): vocoder đã quen
  mel mượt của Matcha nên mel thật thành lạ với nó. Đây là đánh đổi bình thường của tinh chỉnh GTA: bản tinh chỉnh chỉ dùng
  cho đầu ra của Matcha; trần "mel thật → vocoder" trong báo cáo vẫn lấy từ universal.
- Luật 2 (nghe mù 15 cặp, `ket_qua_nghe_ab (1).csv`): bản tinh chỉnh 50k thắng 13, thua 1, hòa 1 (kiểm định dấu p ≈ 0,002);
  bị đánh dấu rè ở 1/15 cặp, demo ở 8/15. Thắng cả 5 giọng (manh_tuan 2 thắng 1 hòa, news_01 2 thắng 1 thua). Bản mới còn
  nhỏ tiếng hơn (đỉnh trung vị 0,71 so với 0,87) mà vẫn thắng, nên không phải nhờ to hơn. → **Áp dụng cho web.** Luật 3
  không cần (rè 1/15 < 5/15).
- Lần này UTMOS ngược với tai (lần 18/11 thì khớp): UTMOS không thay được nghe mù khi so các vocoder khác nhau.
- Cấu hình web: v1 + HiFi-GAN tinh chỉnh `g_00050000`, khử rè 0,00025; chế độ zero-shot tự chuyển về universal + 0,02
  (luật 4). `tools_vi/app.py --hifigan-ft`; thanh khử rè tự đặt theo vocoder.

### 3.7. Cải thiện mô hình âm học: nhịp, câu ngắn, hong_nhung, điều khiển nhịp và ngữ điệu

_Thêm 21/11/2026, trước khi có kết quả. Mọi luật quyết định ở mục này viết trước khi đo và không sửa sau khi thấy số. Lệnh
chạy: `matcha_prep/THUE_MAY.md` mục 13 (viết khi xong mã). Sửa 26/11/2026, trước khi đo giai đoạn B–D: v2 và 2b trộn
PhoAudiobook như `ct_abc`, để mô hình web vẫn là một mô hình cho cả hai chế độ (P3, 2b, luật 6 của P3, bảng mô hình cho web,
lần thuê)._

**Vì sao.** Sau mục 3.6, lỗi nghe được của v1 (`ct_abc_step=019999`, cấu hình web) nằm ở nhịp và câu ngắn. Điểm nghe:
audio thật 4,95, v1 4,06; nhóm câu ngắn 3,6–3,8 so với câu vừa và dài 4,25–4,4; hong_nhung 3,17, manh_tuan 3,67, ba giọng
còn lại 4,2–4,5. Chẩn đoán từ số liệu đã có:

1. **Nhịp.** C rút nhiễu độc lập cho từng ký hiệu (`duration_flow.py`, hàm `sample`), bộ ước lượng mỗi bước chỉ nhìn ±2 ký
   hiệu, nên ngừng hay không ở mỗi dấu phẩy là một lần tung riêng. `ct_a` (độ dài tất định) ngừng ở 97 % dấu phẩy
   Audiobook nhưng chỉ 0,30 s; v1 ngừng đủ dài (0,61 s; thật 0,71 s) nhưng mất 10–14 % chỗ ngừng ở phẩy và thêm 0,52 chỗ
   ngừng sai mỗi câu (`ct_a` 0,23; mel thật qua vocoder 0,04). Ở `pho_nen_c` (encoder và decoder đóng băng) CER vẫn tăng
   1,2 / 1,1 → 2,4 / 2,1 (Phụ lục C): phần tăng chỉ do độ dài lấy mẫu. DUR_T 0 tương đương lấy trung vị theo từng ký hiệu
   (độ dài 0,72, ngừng ở phẩy −16 điểm, đã loại 18/11), nên muốn bớt ngẫu nhiên phải lấy trung bình theo giây. Độ dài trung
   bình đã đúng (0,97–0,99), nên sửa được lúc sinh.
2. **Câu ngắn.** Mô hình nền chỉ gặp câu 10–15 s; dữ liệu tinh chỉnh có p1 = 63 ký tự, 1 clip dưới 40 ký tự; clip dưới 345
   khung (khoảng 4 s) không được cắt audio mẫu khi train (`matcha_tts.py`, `_cat_audio_mau`). "Mẹ ơi, con về rồi đây." ra 6
   âm tiết trong 1,2 s.
3. **hong_nhung.** Audio mẫu web 000010 thuộc bộ thu tập 1–4, nhanh hơn (3,40 so với 3,21 âm tiết/s) và hai ASR lệch nhiều
   hơn (cer_2asr 4,7 so với 3,3 %) bộ Người hàng xóm. ID + audio mẫu: 3,79 âm tiết/s, độ dài 0,92, 4,08 ngừng/câu; chỉ ID:
   3,49 / 1,01 / 4,42; thật 3,46 âm tiết/s, 4,80 ngừng/câu. Audio mẫu kéo nhịp theo bộ thu của nó.
4. **Thanh.** Lỗi riêng thanh 0,47 % số âm tiết (mel thật qua vocoder 0,34 %). F0-RMSE 2,18 nửa cung gồm cả ngữ điệu, chưa
   tách được.
5. **Từ nước ngoài.** espeak đánh vần từng chữ cái hoặc ra IPA tiếng Anh; 10,7 % câu train có âm vị tiếng Anh. Mục này
   không sửa (P2 bỏ ngày 25/11/2026, xem P2).
6. **Ngữ điệu tổng thể** đã gần thật (Audiobook: biên F0 p10–p90 9,41 so với 10,18 nửa cung, nPVI 28,8 so với 29,2). Cái
   thiếu cho demo là cách chỉ định chỗ ngắt, nhịp và nhấn.

**Tổng quan.**

| Mục | Sửa | Cách làm | Ở đâu | Giờ 3090 |
|---|---|---|---|---|
| P1 | 1; chữa tạm 2, 3 | Cách lấy độ dài lúc sinh, đệm câu ngắn, audio mẫu hong_nhung | Máy nhà, Colab | 0 |
| P2 | 5 | Bỏ 25/11/2026: không phiên âm bằng từ điển hay luật viết tay | — | 0 |
| 2a | Demo nhịp | Thẻ ngắt, chậm/nhanh, nhấn (độ dài, dB) lúc sinh, không train | Máy nhà | 0 |
| P5 | 4 | Đo dáng và mức thanh, chưa sửa | Máy nhà | 0 |
| P3 | 2, 3 | Tinh chỉnh v2: clip ngắn, audio mẫu ngoài, tách ID theo bộ thu; trộn PhoAudiobook như `ct_abc` | Máy thuê | khoảng 4,2, cộng 1–2 dựng lại PhoAudiobook |
| 2b | Demo ngữ điệu | Điều kiện mức cao độ, dải cao độ, năng lượng theo âm tiết | Máy thuê | khoảng 4,2 |
| P4 | 1, có điều kiện | Bộ độ dài nhìn cả cụm | Máy thuê | thêm 2 mỗi mô hình |
| Z1 | Zero-shot chỉ đúng giới | Đo zero-shot bằng ECAPA có sàn và trần; quyết chỉnh lúc sinh và việc gộp vào lần thuê. **26/11:** web 58 % giống; chỉnh lúc sinh và vocoder không đạt; train thêm chờ Z1-3b. **27/11:** Z1-3b đạt, nhóm đồng ý train nền tới 400k | Máy nhà, CPU | khoảng 39 (nền 30,5 + `pho_nen_c_moi`, `ct_abc_moi` 8,6) |

**Quy ước đo chung.**

- Seed cố định theo câu cho mọi bản (đợt chốt 18/11: chạy lại cùng cấu hình, lỗi mới mỗi giọng lệch 0,5–1,7 điểm).
- Cấu hình web: ID + audio mẫu của `speakers_demo_ct.tsv`, T 0,3, 10 bước ODE, HiFi-GAN `g_00050000` + khử rè 0,00025. Từ
  sau giai đoạn A, cấu hình web gồm cả cách lấy độ dài đã chốt ở P1.
- Chỉ số của `do_de_cuong.py` và `phan_tich_sau.py` trên val 200 câu; khoảng tin cậy 95 % theo cặp câu như đợt 18/11.
- Nghe mù A/B bằng trang của `matcha_prep/trang_nghe.py`: ô đánh dấu kéo dài, ngắt sai, dính chữ, đều đều, rè; trang tự tính
  theo luật và cho tải CSV.
- Biên "không kém" của lỗi mới là +1,0 điểm, như `chot_phuong_an.py` ngày 18/11. _Sửa 23/11/2026, trước khi đo:_ bản đầu ghi
  +0,5, nhưng nửa khoảng tin cậy của hiệu lỗi mới trên 200 câu đã là 0,7–0,9 điểm (đo 18/11), nên +0,5 loại cả cấu hình không
  đổi gì. Áp cho P1, 2a, P3, 2b.
- val ngắn: khoảng 100 đoạn 1–5 s (20 mỗi giọng) cắt từ audio thật của val 200 tại chỗ ngừng có dấu câu, theo căn chỉnh MMS
  đã lưu; văn bản là các từ trong đoạn. Đo lỗi mới so với đoạn thật và tỉ lệ tốc độ sinh/thật.
- Giai đoạn A bỏ câu có từ nước ngoài khỏi mọi số đo và cặp nghe. Danh sách `data/matcha/giai_doan_a/cau_tieng_anh.tsv`
  (`giai_doan_a.py ds-tieng-anh`): câu có từ không theo cấu trúc âm tiết tiếng Việt, có f, j, w, z, hoặc bị espeak tự đọc
  bằng tiếng khác. Gồm 32/200 câu val 200 (news_01 13, news_02 15, manh_tuan 3, anh_khoi 1), 5/100 đoạn val ngắn, 4/30 câu
  thẻ 2a. Trang nghe thay các câu đó bằng câu khác cùng giọng; trang không dính câu bị bỏ giữ y hệt. _Sửa 25/11/2026, sau
  lần đo đầu, theo quyết định của nhóm bỏ tiếng Anh khỏi giai đoạn này (không vì số đo). Luật quyết định không đổi. Báo cáo
  ghi cả số của lần đo đầu, khi còn tính các câu đó._

**Các giai đoạn.**

| Giai đoạn | Dự kiến | Việc | Kết thúc bằng |
|---|---|---|---|
| A. Sửa lúc sinh | 21/11–2/12 | Mã P1, 2a, val ngắn; kiểm thử CPU; đo trên Colab (khoảng 2–3 giờ T4); nghe A/B | Quyết P1, 2a; biết P4 có cần không. **Xong 25/11:** K1, bật thẻ 2a, không đệm, P4 không cần |
| B. Chuẩn bị thuê | 26/11–13/12 (bắt đầu sớm vì A xong 25/11) | MAS toàn bộ train trên CPU; cắt clip ngắn, nghe kiểm; nhãn 2b; đo P5; mã P3, 2b; mã đo zero-shot (SECS ECAPA); filelist trộn; kiểm thử CPU; THUE_MAY mục 13 | Dữ liệu, mã, md5 sẵn sàng. **Xong 26/11** (trang nghe chuyển sang D) |
| Z1. Đo zero-shot ở nhà | 26/11–28/11 (thêm 26/11) | Đo zero-shot bằng ECAPA có sàn và trần trên CPU máy nhà (mục Z1 bên dưới) | Biết chỉnh lúc sinh nào áp được, có gộp vocoder zero-shot hay train thêm vào lần thuê không. **26/11:** không áp chỉnh lúc sinh nào, không thêm vocoder; train thêm chờ Z1-3b (21 mốc, CPU) |
| C. Thuê một lần | sau Z1, chậm nhất khoảng 14/12 | Tải và dựng lại PhoAudiobook; train tiếp mô hình nền tới 400k (dừng sớm theo Z1-3c), `pho_nen_c_moi`, `ct_abc_moi`; v2, 2b trộn PhoAudiobook, đo cả hai chế độ; kiểm vocoder | Kéo về checkpoint, số đo, wav (khoảng 52 giờ thuê; dừng sớm ở 300k thì khoảng 28) |
| D. Nghe và quyết | khoảng một tuần sau C | A/B của P3 và 2b, bài đoán từ nhấn, A/B zero-shot, zero-shot `ct_abc_moi` so với `ct_abc` (cách Z1), chọn mô hình web | Ghi kết quả vào mục này |
| Để sau | tháng 1 | Đối chứng của P3; `ct_doi_chung`, đo `ct_a` (Phụ lục C.7) | Số liệu cho báo cáo |

#### P1. Sửa lúc sinh

**Cách làm.**

- K0: như hiện tại (C lấy mẫu ở T 1,0), seed cố định theo câu.
- K1: 16 mẫu độ dài cho mỗi câu; mỗi ký hiệu lấy trung bình theo giây; làm tròn cộng dồn như cũ. Tổng độ dài kỳ vọng giữ
  nguyên. _Sửa 23/11/2026, trước khi đo:_ bản đầu bỏ 10 % giá trị ở mỗi đầu trước khi lấy trung bình; thử trên CPU với v1,
  cắt tỉa làm câu ngắn đi khoảng 10 % (442 so với 493 khung) vì phân bố độ dài lệch phải, trái với mục đích giữ độ dài.
- K2: lấy mẫu như K0 nhưng chặn: ngừng ở dấu phẩy 0,15–1,0 s, ở dấu kết câu tối đa 1,5 s, giữa hai từ không có dấu câu tối
  đa 0,15 s.
- Đệm câu ngắn: đoạn dưới 60 ký tự (sau khi app gộp câu) được sinh kèm một câu đệm cố định phía sau, rồi cắt ở giữa khoảng
  ngừng sau dấu chấm theo độ dài từng ký hiệu đã biết. Chỉ sửa `doc_van_ban`, không đổi giao diện.
- hong_nhung: audio mẫu 001414 (bộ Người hàng xóm; 3,36 âm tiết/s, cer_2asr 1,1 %, similarity 0,827) thay cho 000010; sau
  đó tốc độ 0,9 so với 1,0 (gộp bài nghe tốc độ 0,9 đang chờ).
- Tùy chọn cho RQ1 (Colab khoảng 30 phút): đo lại luật C của `THUE_MAY.md` 11.6 trên `pho_nen_c` với K1, dùng wav val có
  sẵn trong `data/matcha/pho_nen/wavs`. Báo cáo ghi rõ đây là phương án thêm sau, có luật viết trước.

**Đo.** val 200, cấu hình web, cho K0, K1, K2; val ngắn cho đệm câu ngắn. Chạy trên Colab T4 như đợt 18/11.

**Luật quyết định.**

1. Qua rào, so từng cặp câu với K0: cận trên khoảng tin cậy của thay đổi lỗi mới không quá +1,0 điểm; độ dài trong
   0,95–1,05; phân loại phong cách giảm không quá 5 điểm; và ngừng thêm giảm ít nhất 0,2 chỗ/câu hoặc ngừng ở phẩy tăng ít
   nhất 5 điểm, với khoảng tin cậy không chứa 0.
2. Trong các bản qua rào, bản có lỗi mới thấp nhất vào nghe mù A/B 15 cặp với K0 (3 cặp mỗi giọng); hai bản chênh dưới 0,3
   điểm thì lấy bản ít ngừng thêm hơn. Áp dụng khi thắng nhiều hơn thua và không bị đánh dấu kéo dài hay ngắt sai nhiều hơn
   K0. Thua thì nghe bản đứng sau. Không bản nào đạt thì giữ K0.
3. P4 cần làm khi K1 qua rào nhưng thua A/B và ô "đều đều" được đánh ở ít nhất 5/15 cặp.
4. Đệm câu ngắn: trên val ngắn, lỗi mới giảm (khoảng tin cậy không chứa 0) hoặc |tốc độ sinh/thật − 1| giảm ít nhất 0,1;
   và A/B 10 câu ngắn thắng nhiều hơn thua.
5. hong_nhung: A/B 10 cặp, 001414 so với 000010, thắng nhiều hơn thua và không bị đánh dấu dính chữ nhiều hơn. Sau đó cùng
   luật cho tốc độ 0,9 so với 1,0, với audio mẫu đã chọn.

**Rủi ro.** K1 làm nhịp đều quá (luật 3 chuyển sang P4). Giọng tin tức có thể có kiểu "nửa ngừng" khoảng 0,25 s. Câu đệm có
thể làm đổi ngữ điệu hoặc để lại vết cắt (luật 4 có nghe).

#### P2. Phiên âm từ nước ngoài: bỏ

_Bỏ 25/11/2026, trước khi nghe A/B của P2._ Bản 23/11 phiên âm từ nước ngoài thành âm tiết tiếng Việt trước espeak, bằng từ
điển tsv khoảng 300 mục và luật chuyển chữ viết tay. Nhóm không đi hướng này: chen tiếng Anh (code-switching), nếu làm, phải
do mô hình học từ dữ liệu, không viết tay. Chưa tính tiếng Anh ở đợt này. Đã gỡ P2 khỏi `vi_frontend.py`, app và
`giai_doan_a.py`. Frontend về đúng đường cũ: IPA y hệt dữ liệu train trên cả 6 098 câu train + val. Từ nước ngoài vẫn đi
thẳng qua espeak như trong dữ liệu train. Giai đoạn A bỏ câu có từ nước ngoài khỏi số đo (Quy ước đo chung).

#### 2a. Thẻ điều khiển nhịp lúc sinh (không train)

**Cách làm.** Thẻ gõ trong ô văn bản; frontend và `doc_van_ban` xử lý, không cần giao diện mới. Code cùng đợt P1 vì cùng
khâu tính độ dài.

- `[ngắt]`, `[ngắt 0,6]`: chèn dấu phẩy ẩn và đặt độ dài ngừng; mặc định bằng độ dài ngừng thật ở dấu phẩy của style
  (Audiobook 0,71 s, News 0,32 s).
- `[chậm]…[/chậm]`, `[nhanh]…[/nhanh]`: nhân độ dài các ký hiệu trong cụm với 1,25 hoặc 0,8.
- `[nhấn]…[/nhấn]`: kéo dài từ 1,2 lần và cộng 3 dB vào mel của từ trước vocoder.
- Không có thẻ thì đầu ra y hệt khi chưa có 2a.

**Luật quyết định.** 30 câu val, mỗi câu một thẻ do script chọn ngẫu nhiên, so với chính câu đó không thẻ, cùng seed. Bật
thẻ trên app khi đạt cả hai: cận trên của thay đổi lỗi mới không quá +1,0 điểm; nghe 10 mẫu có thẻ, ít nhất 7 mẫu được chấm
"tự nhiên" hoặc "chấp nhận được". `[nhấn]` của 2a còn là mốc so sánh cho 2b.

#### P5. Thanh điệu: đo, chưa sửa

**Cách làm.** Chạy trên CPU ở giai đoạn B, dùng chung mã đo cao độ với nhãn 2b. F0 bằng parselmouth (như `do_de_cuong.py`)
trên wav val đã có của v1, của mel thật qua vocoder và của audio thật, theo ranh giới âm tiết MMS. Tách dáng (F0 trong âm
tiết trừ trung bình của chính âm tiết đó) khỏi mức (trung bình âm tiết, phần ngữ điệu); vẽ đường cao độ trung bình theo từng
thanh.

**Luật quyết định.** Ở mọi thanh, sai số dáng của v1 so với audio thật không cao hơn của vocoder quá 0,3 nửa cung: không
sửa, ghi vào RQ2 là khác biệt ngữ điệu. Thanh nào vượt: ghi vào phần hạn chế, đề xuất embedding thanh, không làm đợt này.

#### P3. Tinh chỉnh v2

**Cách làm.** Khởi tạo từ `ct_abc_step=019999` (`InitWeights`), 20 000 bước, cùng lr và tỉ lệ bỏ ID, audio mẫu như
`ct_abc`. Dữ liệu theo công thức của `ct_abc` (mục 3.4): dự án × 2 (5 898 clip cũ và khoảng 5 000 đoạn ngắn) cộng
`train_thu.txt` của PhoAudiobook (27 190 dòng, 710 người); dự án khoảng 44 % số dòng, mỗi clip dự án được học khoảng 0,8
lần so với `ct_abc` trên mỗi bước. _Sửa 26/11/2026, trước khi đo:_ bản 21/11 chỉ dùng dữ liệu dự án và giữ `ct_abc` cho
zero-shot (web nạp hai checkpoint). Nhóm chọn giữ một mô hình cho cả hai chế độ như `ct_abc`, nên trộn lại PhoAudiobook;
không vì số đo.

- **Clip ngắn 1–5 s.** MAS bằng v1 trên CPU cho toàn bộ 5 898 clip train (`tools_vi/can_chinh_mas.py`, MAS numpy trong
  `tools_vi/gta_mel.py`). Cắt ở giữa khoảng lặng tại dấu câu, kiểm năng lượng để không cắt vào tiếng nói
  (`matcha_prep/cat_doan_ngan.py`). Dự kiến khoảng 5 000 đoạn; nghe kiểm 20 đoạn trước khi thuê. _Chi tiết thêm 26/11/2026,
  trước khi đo:_ mỗi clip gốc tối đa một đoạn; đoạn chỉ kết thúc ở dấu kết câu hoặc cuối clip và giữ đúng dấu câu gốc (clip
  train đều kết thúc bằng dấu chấm hoặc chấm hỏi, nên chữ phải khớp ngữ điệu cuối đoạn); lặng đầu và lặng cuối không dài hơn
  trung vị của clip cùng giọng; chia đều ba tầng độ dài tiếng 1–2, 2–3,5, 3,5–5 s.
- **Audio mẫu ngoài.** Mỗi đoạn ngắn lấy audio mẫu 3 s từ phần còn lại của cùng clip gốc, không che loss. Filelist thêm một
  cột; không có cột này thì batch và loss y hệt cũ. _Chi tiết thêm 26/11/2026:_ cột ghi vùng liền dài nhất của clip gốc nằm
  ngoài đoạn (`<wav gốc>#<mẫu đầu>-<mẫu cuối>`); lúc train cắt ngẫu nhiên 3 s trong vùng này, như `ct_abc` cắt ngẫu nhiên
  trong chính clip.
- **Tách ID theo bộ thu.** hong_nhung tập 1–4 thành ID 7, manh_tuan Đàn Hương thành ID 8; hàng embedding chép từ ID 1 và 2.
  Không lọc clip. _Chi tiết thêm 26/11/2026:_ bộ thu theo `matcha_prep/bo_thu.tsv` trên cột episode
  (`matcha_prep/dung_filelist_p3.py`), cùng luật cho đoạn ngắn và val 200; hàng chép lúc khởi tạo bằng `InitWeights`
  (`hang_id: {7: [1], 8: [2]}`).
- **Đo trong lúc train:** val 200 (cấu hình web), val ngắn (cả bản có đệm, cho luật 4) và val_zs (luật 6) ở các mốc 5k,
  10k, 15k, 20k.
- **App:** qua luật 6 thì mô hình mới phục vụ cả hai chế độ; không qua thì chế độ chọn giọng nạp mô hình mới, zero-shot giữ
  `ct_abc` (app nạp hai checkpoint).

**Luật quyết định.**

1. Chọn mốc: lỗi mới thấp nhất trong các mốc có độ dài 0,95–1,05 và SECS khác câu không thấp hơn v1 quá 0,01; hai mốc chênh
   dưới 0,3 điểm thì lấy mốc sớm hơn. Chỉ xét các mốc qua luật 6; không mốc nào qua thì xét mọi mốc, và v2 chỉ dùng cho chế
   độ chọn giọng.
2. Áp dụng v2 khi đạt cả ba, so với v1 cùng cách sinh đã chốt ở P1:
   - val 200: cận trên của thay đổi lỗi mới không quá +1,0 điểm, SECS khác câu không giảm quá 0,01;
   - val ngắn: lỗi mới giảm, khoảng tin cậy không chứa 0;
   - nghe mù A/B 20 cặp (mỗi giọng 2 câu ngắn, 1 câu dài, 1 đoạn nhiều câu) thắng nhiều hơn thua, và hong_nhung không bị
     đánh dấu dính chữ nhiều hơn.
3. ID cho web: hong_nhung (ID 1 hay 7), manh_tuan (ID 2 hay 8). A/B 10 cặp mỗi giọng, mỗi bên dùng audio mẫu cùng bộ thu
   với ID đó; lấy bên thắng, hòa thì giữ ID gốc.
4. Đệm câu ngắn còn cần cho v2 không: áp luật 4 của P1 trên v2.
5. Vocoder: trên mel của v2, `g_00050000` phải có CER không cao hơn universal + 0,00025 quá 0,5 điểm (ngưỡng luật 1 mục
   3.6). Đạt thì giữ. Không đạt thì ngay trên máy thuê tinh chỉnh tiếp từ `g_00062098` + `do_00062098` trên mel GTA của v2
   (khoảng 2 giờ), chọn mốc theo luật 1 và nghe theo luật 2 của mục 3.6.
6. Rào zero-shot (_thêm 26/11/2026, trước khi đo_). Đo trên val_zs (141 câu, 5 người chưa gặp) bằng cách sinh zero-shot của
   web: ID rỗng, audio mẫu 3 s lấy từ một câu khác của cùng người (như mục 3.4), K1, T 0,3, 10 bước, HiFi-GAN universal +
   khử rè 0,02, seed theo câu. So với `ct_abc_step=019999` cùng cách sinh, trung bình theo cặp câu: CER không tăng quá 0,5
   điểm và SECS ECAPA giữa câu sinh và audio mẫu không giảm quá 0,01. Qua theo số đo thì nghe mù A/B 10 cặp zero-shot (2
   cặp mỗi người); mô hình mới không thua nhiều hơn thắng thì phục vụ cả hai chế độ.

Đối chứng (cùng khởi tạo, cùng số bước, cùng phần PhoAudiobook, dữ liệu dự án cũ) để sau. Đối chứng chỉ phục vụ báo cáo: tách lợi ích của dữ liệu
mới khỏi lợi ích của việc train thêm (riêng train thêm từ 10k lên 20k bước đã đưa phân loại phong cách từ 83,5 lên 91,5 %);
không dùng để quyết web.

**Rủi ro.** Câu dài đổi cách đọc (rào val 200). Vết cắt xấu (nghe kiểm trước khi thuê). Học lố trên 18 giờ (chọn mốc theo
val). Mỗi ID ít dữ liệu hơn (luật 3 cho giữ ID gốc). Trộn PhoAudiobook làm tác dụng của đoạn ngắn nhỏ hơn (luật 2 vẫn
quyết). Học đoạn ngắn của 5 giọng làm nhánh audio mẫu kém đi với người lạ (luật 6; không qua thì quay về hai checkpoint).

#### 2b. Điều khiển mức cao độ, dải cao độ, năng lượng theo âm tiết

**Cách làm.**

- **Nhãn** cho mọi âm tiết train của dự án, theo ranh giới từ MAS của P3: mức (trung vị nửa cung của các khung có cao độ, trừ trung vị
  của giọng), dải (p90 − p10 nửa cung trong âm tiết), năng lượng (dB trung bình của mel so với trung bình câu). Âm tiết có
  quá ít khung đo được cao độ (thanh ngã, nặng hay bị thanh quản hóa) để trống. Đoạn ngắn của P3 lấy nhãn từ clip gốc.
  _Chi tiết thêm 26/11/2026, trước khi đo (`tools_vi/nhan_2b.py`):_ F0 bằng Praat hai lượt như `do_de_cuong.py`, sàn và trần
  theo ID; "giọng" là ID train sau khi tách (7, 8 riêng). Năng lượng khung tính từ mel như `can_chinh_mas.py`; trung bình câu
  (đoạn ngắn: trung bình đoạn) chỉ gồm các âm tiết không dài quá 0,6 s. Để trống: âm tiết dài hơn 0,6 s, dưới 10 khung F0
  hữu thanh (50 ms) hoặc dưới 30 % khung hữu thanh, dải hơn 12 nửa cung (Praat bắt nhầm quãng tám). Một cờ "có nhãn" chung
  cho cả ba đại lượng.
- **Mô hình.** Ba đại lượng và một cờ "có nhãn" qua lớp chiếu khởi tạo 0, cộng vào đầu ra encoder trước khi chiếu ra mu,
  sau chỗ lấy đầu vào cho bộ độ dài (nhãn không lọt vào bộ độ dài). Không điều khiển đường cao độ từng khung: dáng thanh do
  mô hình tự sinh theo dấu thanh trong âm vị.
- **Train.** Khởi tạo từ `ct_abc_step=019999`, cùng dữ liệu, số bước và siêu tham số như v2, để 2b chỉ khác v2 ở điều kiện.
  Bỏ điều kiện ngẫu nhiên: từng âm tiết với xác suất 0,5, cả câu với xác suất 0,2. Clip PhoAudiobook trong dữ liệu trộn
  không có nhãn: cờ "có nhãn" bằng 0 (_thêm 26/11/2026_). _Chi tiết thêm 26/11/2026, trước khi đo:_ mức, dải, năng lượng
  chia 4, 4, 6 trước lớp chiếu, về cỡ ±2. Phần bỏ ngẫu nhiên của 2b rút bằng generator riêng, không đụng RNG chung. Nhờ vậy,
  cùng seed thì 2b và v2 có cùng thứ tự dữ liệu, cùng đoạn audio mẫu, cùng quyết định bỏ ID, audio mẫu, mu ở mọi bước; hai
  bản chỉ khác điều kiện 2b.
- **Sinh hai lượt, không cần bộ dự đoán cao độ.** Lượt 1 không điều kiện, chính là đầu ra khi không có thẻ. Đo ba đại lượng
  trên đầu ra lượt 1 theo ranh giới âm tiết đã biết. Lượt 2 cùng seed, cùng độ dài: các âm tiết giữ giá trị đo, từ có thẻ
  cộng thêm Δ.
- **Thẻ.** `[nhấn]…[/nhấn]`: độ dài, mức, dải, năng lượng tăng bằng mức chênh giữa 10 % từ nổi bật nhất và từ trung vị
  trong dữ liệu thật của giọng đó. `[cao]…[/cao]`, `[thấp]…[/thấp]`: mức ±2 nửa cung, chỉnh được (`[cao 3]`). Δ bị chặn ở
  p95 độ lệch của giọng đó trong dữ liệu. _Chi tiết thêm 26/11/2026, trước khi đo:_ Δ và mức chặn tính riêng theo ID và theo
  thanh (thanh đọc từ ký hiệu thanh trong IPA), vì mức và dải phụ thuộc thanh: Δ cho âm tiết thanh ngang không lấy từ âm
  tiết thanh ngã. Độ nổi bật là trung bình z-score bền (trung vị, MAD) của log độ dài, mức và năng lượng. Dải không dùng để
  chọn: dải trong một âm tiết nhiễu, thử 280 clip thấy chọn theo cả dải cho Δ dải thanh ngang tới +6 nửa cung. Bỏ âm tiết
  đầu câu, cuối câu, âm tiết mang dấu câu và âm tiết ngay sau dấu câu. "Từ trung vị" là các âm tiết ở phân vị 45–55 của độ
  nổi bật. Mức chặn là p95 của |giá trị − trung vị| trong ID và thanh.
- **Giới hạn dữ liệu.** Train có 86 clip chứa câu hỏi và 5 dấu chấm than; hai giọng tin tức không có câu hỏi nào; văn bản
  không có dấu thoại. Mô hình học được "nhấn thế nào", không học được "khi nào": chỗ nhấn do người dùng đặt thẻ.

**Đo.** Trên máy thuê, ở 4 mốc:

- lượt 1 trên val 200, cấu hình web, so với mốc đã chọn của v2; lượt 1 trên val_zs theo luật 6 của P3;
- khớp điều khiển: mỗi câu val một từ `[nhấn]` do script chọn ngẫu nhiên (bỏ từ đầu, từ cuối câu và hư từ trong danh sách
  cố định); Δ mức đo được trên lượt 2 so với lượt 1;
- lỗi mới và lỗi riêng thanh ở từ được nhấn, lượt 2 so với lượt 1.

Sau khi kéo về: bài nghe đoán từ nhấn, 30 câu val của 3 giọng truyện (10 mỗi giọng). Mỗi câu hai bản trên cùng mốc 2b: kiểu
2a (chỉ kéo dài và cộng dB) và kiểu 2b (thêm Δ qua mô hình), trộn ngẫu nhiên. Người nghe không biết từ nào được nhấn, chọn
từ nghe thấy được nhấn hoặc "không nghe ra". Giọng tin tức đo riêng, không tính vào luật.

**Luật quyết định.**

1. Chọn mốc (tự động, trên máy thuê): trong các mốc mà lượt 1 qua rào so với v2 (cận trên của thay đổi lỗi mới không quá
   +1,0 điểm; độ dài 0,95–1,05; SECS khác câu không giảm quá 0,01) và khớp điều khiển (Δ đo được / Δ yêu cầu trong 0,7–1,3
   ở ít nhất 80 % số từ), lấy mốc khớp điều khiển cao nhất; chênh dưới 5 điểm thì lấy mốc sớm hơn. Không mốc nào đạt: 2b
   không đạt, báo cáo kết quả âm tính. Rào zero-shot (luật 6 của P3, trên lượt 1): chỉ xét các mốc vừa đạt vừa qua rào;
   không mốc nào như vậy thì chọn như trên, và 2b chỉ dùng cho chế độ chọn giọng.
2. Giữ thanh: ở từ được nhấn, lỗi mới và lỗi riêng thanh của lượt 2 không cao hơn lượt 1 quá 1 điểm.
3. Không thẻ không kém v2: nghe mù A/B 15 cặp (lượt 1 của 2b so với v2), số thắng không ít hơn số thua.
4. Nghe đoán: kiểu 2b đúng ít nhất 70 % trên 3 giọng truyện, và cao hơn kiểu 2a ít nhất 10 điểm.

**Rủi ro.** Decoder bỏ qua điều kiện (luật 1 bắt). Δ lớn làm méo thanh (luật 2; Δ có chặn). Chất lượng khi không có thẻ giảm
(luật 1 và 3). Giọng tin tức dải hẹp nên nhấn yếu (báo riêng).

#### Mô hình cho web sau giai đoạn D

| P3 | 2b | Mô hình web | Chế độ zero-shot |
|---|---|---|---|
| Không đạt | Bất kỳ | v1 (`ct_abc`) cùng các phần P1, 2a đã áp dụng; 2b chỉ báo cáo | Cùng mô hình, như hiện nay |
| Đạt | Đạt cả 4 luật | 2b: `[nhấn]` qua mô hình, thêm `[cao]`, `[thấp]` | Cùng mô hình nếu 2b qua luật 6 của P3; không thì `ct_abc` |
| Đạt | Không đạt | v2 cùng thẻ 2a | Cùng mô hình nếu v2 qua luật 6 của P3; không thì `ct_abc` |

Vocoder theo chế độ, không đổi: chọn giọng dùng HiFi-GAN tinh chỉnh (luật 5 của P3), zero-shot dùng universal + khử rè 0,02
(mục 3.6, luật 4; nghe thử 25/11/2026: universal hơn BigVGAN v2). _Sửa 26/11/2026:_ bản 21/11 giữ `ct_abc` cho zero-shot
trong mọi trường hợp.

**Kết quả giai đoạn C (30/11/2026).** v2 và 2b khởi tạo từ `ct_abc_step=019999` (luật Z1-3c ra Dừng), train đủ 20 000
bước, đo trên máy thuê (`do_p3/_giai_doan_c/bao_cao_giai_doan_c.md`). val 200: 168 câu (bỏ 32 câu có từ nước ngoài);
val_zs: 141 câu. Mức v1: lỗi mới 2,96 điểm, độ dài 0,959, SECS khác câu 0,771. Hiệu so với v1 theo cặp câu [khoảng tin cậy
95 %]; 2b so với v1 vì không có mốc v2 được chọn.

| Mốc | v2: hiệu lỗi mới | v2: độ dài | v2: hiệu SECS khác câu | 2b: hiệu lỗi mới | 2b: độ dài | 2b: hiệu SECS khác câu | 2b: khớp điều khiển (tỉ lệ trung vị) |
|---|---|---|---|---|---|---|---|
| 5k | +0,50 [−0,01; +1,01] | 0,915 | −0,019 [−0,022; −0,017] | +0,88 [+0,27; +1,48] | 0,900 | −0,019 [−0,022; −0,017] | 3,1 % (0,04) |
| 10k | +0,39 [−0,14; +0,91] | 0,923 | −0,012 [−0,015; −0,009] | +0,31 [−0,28; +0,89] | 0,936 | −0,012 [−0,015; −0,009] | 3,1 % (0,05) |
| 15k | +0,43 [−0,14; +0,99] | 0,930 | −0,016 [−0,019; −0,013] | +0,63 [+0,06; +1,20] | 0,918 | −0,018 [−0,021; −0,015] | 6,2 % (0,05) |
| 20k | +0,96 [+0,38; +1,55] | 0,901 | −0,018 [−0,020; −0,015] | +0,23 [−0,24; +0,70] | 0,901 | −0,016 [−0,018; −0,013] | 4,9 % (0,08) |

- **P3 không đạt ở luật 1.** Không mốc nào có độ dài trong 0,95–1,05: v2 đọc nhanh hơn v1 khoảng 3–6 %. SECS khác câu đều
  giảm quá 0,01, khoảng tin cậy nằm hẳn dưới 0. Lỗi mới không giảm ở mốc nào. Rào zero-shot (luật 6) thì qua ở cả 4 mốc:
  hiệu CER từ −0,37 đến +0,05 điểm, hiệu SECS ECAPA từ −0,010 đến +0,001.
- **2b không đạt ở luật 1, báo cáo âm tính.** Không mốc nào qua rào, vì cùng lý do độ dài và SECS như v2. Khớp điều khiển
  chỉ đạt 3–6 % số từ (cần 80 %). Tỉ lệ Δ đo được / Δ yêu cầu có trung vị 0,04–0,08, nghĩa là decoder gần như bỏ qua điều
  kiện; đây là rủi ro đã nêu ở trên.
- **Theo bảng trên, web giữ v1 (`ct_abc`) cùng K1 và thẻ 2a**, zero-shot dùng cùng mô hình như hiện nay. Các phần sau không
  cần làm nữa: tinh chỉnh vocoder (luật 5 chỉ áp cho mốc v2 được chọn), A/B 20 cặp, chọn ID 7/8, A/B zero-shot của P3, và
  các luật 2–4 của 2b.
- **Chưa kiểm, chỉ ghi cho báo cáo.** Có thể có hai nguyên nhân. Thứ nhất, đoạn ngắn có lặng đầu, lặng cuối bị giới hạn ở
  trung vị của giọng, có thể làm mô hình ngừng ngắn hơn. Thứ hai, `g_00050000` tinh chỉnh trên mel GTA của `ct_abc`, có thể
  lệch với mel v2 và làm SECS giảm. Việc còn làm ở nhà cũng chỉ phục vụ báo cáo và không đổi quyết định: lấy số val ngắn của
  v2 so với v1 từ `val_ngan/_bao_cao_*` để biết đoạn ngắn có giúp câu ngắn không. `ct_doi_chung` 10 000 bước train cùng lần
  thuê, phục vụ RQ1.

#### Z1. Đo zero-shot tầng 1 ở máy nhà (_thêm 26/11/2026, trước khi đo_)

**Vì sao.** Tài nghe zero-shot trên web với hai audio mẫu tự thử (`zeroshot_nam.wav` 4,5 s, `zeroshot_nu.wav` 3,6 s):
giống khoảng 30–40 %, chỉ đúng giới. Số đo hiện có không thấy điều này: theo SECS WavLM-base, `ct_abc` đi được 91 % quãng
từ giọng người khác (0,754) tới audio thật (0,964), tức thang này đã bão hòa; mô hình nền dừng ở 200 000 bước theo chính thang
này; zero-shot chưa có số ECAPA. P3 và 2b không nhắm vào người lạ (chỉ có rào luật 6). Đo trước khi thuê để biết việc gì đáng
gộp vào lần thuê, vì PhoAudiobook chỉ nên tải một lần.

**Cách đo.** `matcha_prep/zs_tang1.py` (`sinh`, `do`, `phan-tich`), CPU máy nhà.

- Câu: 25 câu val_zs, 5 người chưa gặp × 5 câu, bỏ 16 câu có từ nước ngoài theo ba điều kiện của giai đoạn A; audio mẫu
  3 s lấy từ một câu khác của cùng người. Hai file của Tài, mỗi file làm audio mẫu cho 5 câu đầu, đọc như tab zero-shot
  (−20 LUFS).
- Tám cách sinh, cùng seed theo câu nên so được theo cặp câu: web (`ct_abc` 19 999, ID rỗng, K1, T 0,3, 10 bước, universal
  + khử rè 0,02); T 0,667; CFG 2 kiểu `giong`; audio mẫu 6 s; vocoder ft050k + khử rè 0,00025; mô hình nền ở 100k, 150k,
  200k bước.
- Số chính: SECS cặp = cos ECAPA giữa câu sinh và câu thật cùng câu của đúng người, tham chiếu cố định cho mọi cách sinh.
  % giống = (SECS cặp − sàn) / (trần − sàn), với trần = câu thật khác của cùng người, sàn = câu thật của người lạ cùng giới
  (trung vị F0 dưới 165 Hz là nam). val_zs chỉ có 1 người nam nên người đó không có % giống; các luật dùng SECS cặp nên vẫn
  đủ 25 câu.
- CER: PhoWhisper-medium trên 5 cách sinh của `ct_abc` và trên câu thật. Khoảng tin cậy 95 % theo cặp câu.

**Luật** (Δ so với cách web, theo cặp câu):

1. Chỉnh lúc sinh (T 0,667, CFG 2, audio mẫu 6 s). Đạt tầng 1 khi Δ SECS cặp ≥ +0,02 với cận dưới > 0 và Δ CER ≤ +1,0
   điểm. Đạt thì kiểm lại trên máy thuê ở 141 câu val_zs với ASR của luật 6. Áp vào web khi Δ SECS cặp ≥ +0,01 (cận dưới
   > 0), Δ CER ≤ +0,5 điểm và nghe mù A/B 10 cặp không thua nhiều hơn thắng. Hai cách trở lên đạt thì thử thêm tổ hợp.
2. Vocoder: ft050k so với universal, cùng ngưỡng tầng 1 như luật 1. Đạt thì gộp vào lần thuê: tinh chỉnh HiFi-GAN từ
   universal (`g_02500000` + `do_02500000`, như mục 3.6) trên mel GTA zero-shot (ID rỗng, audio mẫu từ câu khác cùng người)
   của người PhoAudiobook trong `train_thu.txt`, khoảng 7 giờ. Chọn mốc trên val_zs: CER không quá universal + 0,5 điểm,
   SECS cặp cao nhất; rồi A/B 10 cặp. Không đạt: zero-shot giữ universal.
3. Train thêm: mô hình nền 200k − 150k có Δ SECS cặp ≥ +0,01 với cận dưới > 0 thì đường còn đi lên, đề xuất train tiếp và
   nhóm quyết riêng (20–30 giờ; v2 và 2b phải khởi tạo từ bản mới). Không đạt: không train thêm trên cùng dữ liệu; chỗ nghẽn
   là số người nói, thêm người (ViMD) là việc sau hạn.
4. Audio của Tài: chỉ số audio mẫu (câu sinh so với chính audio mẫu, cùng cách tính sàn và trần; trần lấy trung bình val_zs
   vì không có câu thật thứ hai) của từng file ở cách web thấp hơn val_zs quá 15 điểm thì ghi lệch miền thu âm là một nguyên
   nhân và viết hướng dẫn thu audio mẫu. Không thêm việc train.
5. Báo % giống của cách web trên val_zs cạnh cảm nhận 30–40 % của Tài.

Giai đoạn C hoãn đến khi có kết quả Z1. Việc thuê thêm theo luật 2, 3 ghi vào THUE_MAY trước khi thuê.

**Kết quả Z1 (26/11/2026, `do_zs_tang1/bao_cao_tang1.md`).** Trần trung bình 0,858, sàn 0,361.

- Luật 5. Web đạt 58 ± 8 % giống trên val_zs (SECS cặp 0,668 ± 0,039; CER 1,1 %). Tài nghe `nghe.html`: web, T 0,667,
  CFG 2 cùng một mức, "nhận ra giọng audio mẫu nhưng ở mức trung bình thấp". Cảm nhận 30–40 % trước đó là trên file tự thu.
- Luật 1, không áp cách nào. T 0,667 tăng +0,017 ± 0,013, dưới ngưỡng +0,02. CFG 2 tăng +0,025 ± 0,015 nhưng CER tăng
  +1,1 ± 0,9 điểm, quá ngưỡng 1,0. Audio mẫu 6 s đổi −0,004 ± 0,014. Hai cách tốt nhất chỉ thêm khoảng 4 điểm % giống, so
  với 42 điểm còn thiếu để tới trần. Web giữ nguyên; lần thuê không kiểm lại các cách này.
- Luật 2, không đạt. ft050k −0,025 ± 0,016, CER +2,4 điểm. Zero-shot giữ HiFi-GAN universal, không thêm 7 giờ tinh chỉnh
  vocoder.
- Luật 3, đạt trên giấy: nền 200k − 150k tăng +0,035 ± 0,018. Nhưng tách theo người thì phần tăng dồn vào hai người:
  Mai_Phương (người nam duy nhất) +0,092, cả 5 câu đều tăng; Sài_Gòn_Voice +0,048. Ba người còn lại từ −0,005 đến
  +0,032. Đoạn 150k − 100k gần như phẳng: +0,002 ± 0,019. Mô hình nền train với LR cố định 1e-4, không EMA, nên các mốc
  dao động; ba mốc chưa đủ cho quyết định khoảng 30 giờ thuê. Vì vậy kiểm thêm Z1-3b trước khi quyết.
- Luật 4. File nam 55 điểm so với 72 của val_zs, thấp hơn rõ. File chỉ có 2,9 s tiếng nói, đoạn 3 s mô hình nhận có
  83 % tiếng nói; audio mẫu val_zs có 86–100 %. Sàn của giọng nam chỉ dựa trên 1 người nên số này kém chắc. File nữ 68,
  không thấp hơn rõ. Đã thêm hướng dẫn thu ở tab zero-shot của web: đọc liền 5–10 s, giọng tự nhiên, phòng yên, không nhạc
  nền. Đoạn 3 s dưới 85 % tiếng nói thì web báo nên thu lại (`AM_TIENG_NOI_TOI_THIEU`). Hai cây `tools_vi/` giữ y hệt.

**Z1-3b. Xu hướng của mô hình nền qua 21 mốc (_viết 26/11/2026, trước khi đo_).**

- Cách đo. Sinh lại 25 câu val_zs ở mọi mốc cách nhau 5 000 bước, từ 100k đến 200k: 18 mốc mới, cùng cách sinh với dòng
  nền của Z1 (lệnh `zs_tang1.py sinh --xu-huong`, rồi `do`, rồi `xu-huong`), rồi đo SECS cặp.
- Số chính. Mức tăng mỗi lần gấp đôi số bước, tức hệ số góc của SECS cặp theo log2(bước). Từ 100k lên 200k là một lần
  gấp đôi; từ 200k lên 400k là lần kế tiếp.
- Khoảng tin cậy. Tính hai cách, theo câu (25 hệ số góc) và theo mốc (phần dư của 21 mốc, t với 19 bậc tự do), rồi lấy
  khoảng rộng hơn.
- Chạy thử CPU (3 mốc × 6 câu): sinh lại mốc 100k cho đầu ra trùng lần đo Z1, cos ECAPA ≥ 0,9999.
- Thiết bị (_27/11/2026_). Tài chạy trên GPU máy nhà (RTX 2050 4 GB; sinh và ECAPA đều dưới 1 GB). CUDA cho nhiễu khác CPU
  dù cùng seed, nên sinh lại đủ 21 mốc vào thư mục mới `do_zs_xu_huong_gpu`, để mọi mốc cùng một thiết bị. Ba mốc chung
  với Z1 (100k, 150k, 200k, chạy CPU) dùng để kiểm lệch (`xu-huong --so-voi`). Lệch trung bình phải gần 0; lệch tuyệt đối
  cho biết SECS cặp từng câu dao động bao nhiêu do nhiễu. Đường đo không cần ASR nên bước `do` bỏ hẳn ASR.

Luật:

- Đạt khi đủ ba điều kiện: hệ số góc ≥ +0,03 mỗi lần gấp đôi, tức khoảng 6 điểm % giống; cận dưới > 0; ít nhất 4/5
  người có hệ số góc dương. Ngưỡng +0,03 đặt cao hơn mức tăng của CFG 2 (+0,025), vì Tài xếp CFG 2 cùng mức với web.
- Đạt thì đề xuất train tiếp mô hình nền tới 400k: khoảng 30 giờ (1,83 bước/s như lần train nền), v2 và 2b khởi tạo lại
  từ bản mới. Nhóm quyết; cách train và chi phí ghi vào THUE_MAY trước khi thuê.
- Không đạt thì không train thêm trên cùng dữ liệu. Zero-shot giữ mức hiện tại và ghi là giới hạn: chỗ nghẽn là số người
  nói (710). Giai đoạn C thuê như kế hoạch, 11–12 giờ.

**Kết quả Z1-3b (27/11/2026, GPU máy nhà, `do_zs_xu_huong_gpu/bao_cao_xu_huong.md`).** Đạt.

- Mỗi lần gấp đôi số bước, SECS cặp tăng +0,045 ± 0,018 (cận dưới +0,027). % giống tăng +6,5 ± 3,4 điểm; số này chỉ
  tính trên 4 người nữ.
- Cả 5/5 người tăng: Mai_Phương +0,104, Sài_Gòn_Voice +0,069, 50_Nghệ_Sĩ +0,027, William_Whitehead +0,023,
  Nhật_Ngữ_Minh_Việt +0,001.
- Chưa thấy chậm lại: nửa sau (150k–200k) tăng +0,068 mỗi lần gấp đôi, nửa đầu (100k–150k) +0,039. Phần dư giữa các
  mốc gần như độc lập (tự tương quan bậc 1 là −0,14).
- Kiểm thiết bị: GPU − CPU ở 3 mốc chung là −0,002 ± 0,006. Mỗi câu dao động khoảng 0,014 do nhiễu.
- Dự kiến ở 400k, nếu mỗi lần gấp đôi vẫn tăng như cũ: SECS cặp khoảng 0,715, % giống khoảng 66 % (hiện 59 %).
- Theo luật thì đề xuất train tiếp tới 400k. **Nhóm đồng ý ngày 27/11/2026.**

**Kế hoạch train tiếp (_viết 27/11/2026, trước khi thuê_).** Mỗi chặng giữ đúng công thức cũ, chỉ đổi điểm khởi tạo. Như
vậy chênh lệch về sau quy được cho mô hình nền mới.

| Chặng | Config | Khởi tạo | Bước | Giờ (theo log cũ) | Vì sao cần |
|---|---|---|---|---|---|
| Nền tiếp | `pho_nen_tiep` | trạng thái đầy đủ của `pho_nen_step=199999` (trọng số, Adam, bước) | 200k → 400k | khoảng 30,5 | Nguồn của mức tăng zero-shot |
| C trên nền mới | `pho_nen_c_moi` | nền 399 999 | 50 000 | khoảng 4,4 | Bộ độ dài cũ học trên encoder 200k, trong khi P3 đo đúng độ dài và chỗ ngừng |
| v1 mới | `ct_abc_moi` | `pho_nen_c_moi` 49 999 | 20 000 | khoảng 4,2 | v2 cần 5 giọng dự án đã học; cũng là đối chứng cùng nền cho P3 |
| v2, 2b | `p3_v2`, `p3_2b` | `ct_abc_moi` 19 999 | 20 000 mỗi bản | khoảng 8,4 | Như kế hoạch cũ |

- Các luật P3 và 2b giữ nguyên, nhưng so với v1 mới (`ct_abc_moi`), cùng quan hệ khởi tạo như v1 cũ với v2.
  `giai_doan_c.py` tự lấy `ct_abc_moi` làm v1 khi đã đo.
- Năm chặng chạy nối nhau trong một lệnh, nên GPU không nghỉ giữa các chặng.
- Bỏ ý giảm LR ở 40k bước cuối: không đo riêng được tác dụng, lại làm mốc 400k lệch khỏi đường đã đo. LR giữ 1e-4 cố
  định như lần train nền.
- Tổng thời gian thuê khoảng 52 giờ (dựng máy và dữ liệu khoảng 3, năm chặng khoảng 47,5, đo cuối và kéo về khoảng 1,5).
- Giai đoạn D đo thêm zero-shot của `ct_abc_moi` so với `ct_abc` theo cách Z1, ở máy nhà. Đây là mức tăng thật mà web
  nhận được.
- Kiểm thử CPU ngày 27/11:
  - Train tiếp 2 bước từ mốc 199 999 nạp đủ trạng thái, chạy tiếp từ bước 200 000, LR 1e-4, loss 1,42; checkpoint mang
    tên `pho_nen_step=200000`.
  - `pho_nen_c_moi`, rồi `ct_abc_moi` (mỗi chặng 2 bước) nạp đúng trọng số; loss hữu hạn.
  - `kiem_thu_p3.py` đạt mọi mục, có thêm kiểm config của ba chặng mới.
  - Hydra không nhận dấu "=" trong giá trị ghi trên dòng lệnh, nên mọi đường dẫn checkpoint nằm trong yaml. Nhánh dừng
    sớm chọn v1 cũ bằng biến `V1_CKPT`.

**Z1-3c. Dừng sớm ở 300k (_viết 27/11/2026, trước khi train tiếp_).**

- Khi có mốc 299 999, kéo 3 mốc 290k, 295k, 300k về máy nhà. Sinh và đo trên GPU trong `do_zs_xu_huong_gpu`, cùng
  thiết bị với các mốc 190k, 195k, 200k đã có (`zs_tang1.py sinh --xu-huong --moc ...`, rồi `do`, rồi `xu-huong`).
- Số chính: trung bình SECS cặp của 3 mốc mới trừ trung bình 3 mốc 190k–200k, theo cặp câu. Lấy trung bình 3 mốc để
  giảm dao động giữa các mốc.
- Tiếp tới 400k khi mức tăng ≥ +0,013, tức một nửa mức dự kiến +0,027 (hệ số góc +0,045 nhân log2(295/195)).
- Dưới ngưỡng thì dừng chuỗi train và quay về kế hoạch ban đầu: v2, 2b khởi tạo từ `ct_abc` cũ, không làm
  `pho_nen_c_moi` và `ct_abc_moi`. Zero-shot ghi là giới hạn, kèm đường học 100k–300k. Thời gian thuê còn khoảng 28 giờ.

**Kết quả Z1-3c (29/11/2026, đo muộn).** Lẽ ra đo khi vừa có mốc 300k, nhưng bị bỏ sót. Lúc đo, mô hình nền đã train tới
400k (14:44) và `pho_nen_c_moi` đã chạy được khoảng 25 000/50 000 bước. Đo trên GPU máy nhà, cùng 25 câu val_zs, trong
`do_zs_xu_huong_gpu/bao_cao_xu_huong.md`, mục 5 và 6.

| So với trung bình 190k–200k | SECS cặp | % giống | Dự kiến theo hệ số góc 100k–200k |
|---|---|---|---|
| 290k–300k (luật) | +0,005 ± 0,010 | +2,1 ± 2,0 | +0,027 |
| 390k–400k (đo thêm, không phải luật) | +0,016 ± 0,010 | +4,6 ± 2,3 | +0,046 |

- Luật báo **Dừng**, vì +0,005 thấp hơn ngưỡng +0,013.
- Áp luật đã viết: tắt chuỗi, v2 và 2b khởi tạo từ `ct_abc` cũ (`V1_CKPT`). Bỏ phần còn lại của `pho_nen_c_moi`, bỏ
  `ct_abc_moi`, và bỏ phép so zero-shot `ct_abc_moi` với `ct_abc` ở giai đoạn D.
- Train thêm 200k bước có tăng thật: ở 400k, cận dưới vẫn trên 0. Nhưng mức tăng chỉ bằng khoảng một phần ba đường đã khớp
  ở 100k–200k, tức đường học đang chậm lại.
- Ghi vào báo cáo: zero-shot là giới hạn, kèm đường học 100k–400k. Từng mốc: 200k 0,676 (59 %), 300k 0,682 (63 %), 400k
  0,698 (65 %). Chỗ nghẽn nhiều khả năng là số người nói, không phải số bước.
- Sáu mốc 290k–300k và 390k–400k đã ở `runs/matcha_pho_nen_tiep/checkpoints`.

Mã (26/11/2026): `tools_vi/sinh_audio_mau.py` thêm `--vocoder hifigan_ft`, `--giay-audio-mau`, `--audio-mau-rieng`,
`--khong-khac` (hai cây `tools_vi/` giữ y hệt); `matcha_prep/zs_tang1.py` mới. Chạy thử đủ ba lệnh trên CPU (6 câu, 4 cách
sinh, 1 câu mỗi file): CPU sinh khoảng 1 giây cho mỗi giây audio, ASR khoảng 10 giây mỗi câu.

#### Z2. Zero-shot mức 1: chỉnh lúc sinh (_viết 02/12/2026, trước khi đo_)

**Vì sao.** Sau giai đoạn C, nhóm muốn cải thiện zero-shot nhưng giữ một mô hình cho hai chế độ (quyết định 02/12/2026).
Vì vậy mức này chỉ đổi cách sinh, không đổi trọng số của `ct_abc`. Có bốn việc không đo:

- Giảm khử rè. Trên mel do mô hình sinh của 5 giọng dự án, SECS gần như không đổi: 0,710 với 0,00025 và 0,718 với 0,02
  (`do_vocoder/so_vocoder`). Khử rè chỉ làm giảm SECS trên mel thật.
- Dùng mô hình nền 400k cho zero-shot. Cách này trái nguyên tắc một mô hình, và mức tăng +0,030 được nhóm đánh giá là không
  đáng.
- Trung bình trọng số của nhiều mốc. Cách này đổi trọng số của cả hai chế độ.
- Làm sạch audio mẫu thu ở nhà. File thu ở nhà không có câu thật để so, nên không đo được theo luật.

**Cách đo.** Chạy `matcha_prep/zs_muc1.py` với bốn lệnh `gan-nhat`, `sinh`, `do`, `phan-tich`, trên GPU máy nhà, vào thư mục
`do_zs_muc1`.

- Dùng 25 câu val_zs và đúng các audio mẫu của Z1. Cách web được sinh lại trên cùng thiết bị để làm mốc so.
- Mọi cách sinh khác chỉ khác web ở đúng một điểm:

| Nhãn | Cách sinh |
|---|---|
| bigvgan | BigVGAN v2 thay HiFi-GAN universal, cùng mel |
| knn1 | ID của người train có tâm giọng gần audio mẫu nhất, cộng audio mẫu |
| knn10 | ID trộn của 10 người gần nhất, trọng số theo độ giống, cộng audio mẫu |
| cfg2sau | CFG 2 chỉ ở 5 bước Euler cuối (t ≥ 0,5) |
| cfg2giua | CFG 2 chỉ ở 5 bước giữa (0,2 ≤ t < 0,7) |
| chon8 | 8 bản (4 cửa sổ audio mẫu × 2 seed), giữ bản gần cả câu nguồn audio mẫu nhất |
| cfg2 | CFG 2 ở mọi bước; chỉ làm đối chứng cho hai dòng CFG trên (đã không đạt ở Z1) |

- **Tâm giọng.** Mỗi người lấy 10 câu, trên 710 người PhoAudiobook của tập tinh chỉnh.
- **Hai mô hình đo giọng tách riêng.** Tìm người gần nhất và chọn bản dùng WavLM-SV. Số chính vẫn là SECS cặp đo bằng ECAPA
  như Z1, để không chọn và chấm bằng cùng một mô hình.
- **Tham chiếu để tìm người và chọn bản** là cả câu nguồn của audio mẫu (trên web là file người dùng tải lên). Không bao giờ
  dùng câu đích.
- **CER** đo bằng PhoWhisper-medium. Với chon8, CER là của bản được chọn.

**Luật** (so với web theo cặp câu):

1. Z2-1. Một cách đạt khi Δ SECS cặp ≥ +0,02 với cận dưới > 0, và Δ CER ≤ +1,0 điểm (như luật 1 của Z1).
2. Z2-2. Thử sáu cách cùng lúc nên dễ có cách đạt nhờ may. Vì vậy cách đạt Z2-1 phải được kiểm lại trên 100 câu val_zs còn
   lại (sinh `--n 125`, phân tích `--bo-dau 25`):
   - Ngưỡng: Δ SECS cặp ≥ +0,01 với cận dưới > 0, và Δ CER ≤ +0,5 điểm.
   - Đạt thì nghe mù A/B 10 cặp với web. Không thua nhiều hơn thắng thì áp vào tab zero-shot.
3. Z2-3. Có từ hai cách đạt Z2-2 trở lên thì thử tổ hợp của chúng, với cùng các ngưỡng.
4. Không cách nào đạt thì zero-shot giữ cấu hình web. Báo cáo ghi rằng chỉnh lúc sinh không đủ, kèm số đo.

**Chạy thử CPU (02/12/2026).**

- Sinh lại 2 câu theo cách web bằng mã mới: lệch tối đa 1 đơn vị mẫu so với file của Z1.
- Cửa sổ thứ hạng 0 trùng cách chọn cũ ở 2 000/2 000 trường hợp ngẫu nhiên.
- Bốn lệnh chạy đủ ở cỡ nhỏ (20 người, 3 câu, 2 bước ODE). Bản w1s1 của chon8 trùng cách web.

Mã:

- `tools_vi/sinh_audio_mau.py` thêm `--gan-nhat`, `--k-gan-nhat`, `--cfg-khoang`, `--ung-vien`.
- `tools_vi/audio_mau.py` thêm thứ hạng cửa sổ.
- `synthesise_rounded` và `CFM.solve_euler` thêm `cfg_khoang`.
- Tắt các cờ mới thì đầu ra như cũ. Hai cây `tools_vi/` và `matcha/` giữ y hệt nhau.

**Kết quả Z2-1 (03/12/2026, `do_zs_muc1/bao_cao_muc1.md`).** Sinh trên GPU máy nhà. Bước đo hết bộ nhớ GPU nên đo và phân
tích trên Colab T4 (`matcha_prep/dong_goi_colab_zs.py`). Mốc web đạt SECS cặp 0,666, tức 57 % giống, khớp Z1 trên CPU
(0,668).

| Cách | Δ SECS cặp | Δ % giống | Δ CER (điểm) | Kết quả |
|---|---|---|---|---|
| bigvgan | −0,019 ± 0,013 | −4 ± 3 | −0,2 ± 0,4 | không đạt; cả 5 người đều giảm |
| knn1 | −0,005 ± 0,014 | −2 ± 4 | +0,3 ± 0,6 | không đạt |
| knn10 | −0,005 ± 0,012 | 0 ± 3 | 0,0 ± 0,7 | không đạt |
| cfg2sau | +0,013 ± 0,006 | +2 ± 1 | 0,0 ± 0,3 | không đạt |
| cfg2giua | +0,029 ± 0,010 | +5 ± 3 | −0,2 ± 0,5 | **đạt** |
| chon8 | −0,003 ± 0,018 | 0 ± 4 | +0,2 ± 0,7 | không đạt |
| cfg2 (đối chứng) | +0,029 ± 0,015 | +6 ± 4 | +0,9 ± 1,0 | không xét luật |

- **cfg2giua** tăng ở 21/25 câu và 4/5 người; riêng Nhật_Ngữ_Minh_Việt −0,004. Về CER, 4 câu xấu đi và 5 câu tốt lên. CFG ở
  mọi bước làm 10 câu xấu đi, câu nặng nhất tăng 7,7 điểm. Hai cách tăng SECS bằng nhau, nhưng bỏ hai bước đầu (t < 0,2) thì
  hết lỗi đọc. Vậy lỗi đọc của CFG nằm ở các bước đầu, còn phần tăng giống giọng nằm ở đoạn giữa.
- **knn** gần như là phép thử yếu: WavLM-SV gần bão hòa. Độ giống của người gần nhất là 0,984, mà giữa các người train với
  nhau cũng đã 0,987, nên việc chọn người gần như ngẫu nhiên.
- **chon8**: kể cả biết trước câu thật và chọn đúng bản tốt nhất theo ECAPA thì SECS cặp cũng chỉ 0,689 (+0,023). Các lần sinh
  khác nhau rất ít về độ giống, nên chỗ thiếu nằm ở hệ thống chứ không do ngẫu nhiên.
- **Nhật_Ngữ_Minh_Việt** gần như không đổi với mọi cách, cũng như trên đường học 100k–400k (+0,001).
- **Theo luật:** cfg2giua sang Z2-2, kiểm lại trên 100 câu mới trong `do_zs_muc1_lai`. Các cách còn lại không áp.

**Kết quả Z2-2 (03/12/2026, `do_zs_muc1_lai/bao_cao_muc1.md`).** Đo trên 100 câu val_zs mới, đã bỏ 25 câu của lượt đầu. Mốc
web đạt SECS cặp 0,680, tức 63 ± 4 % giống.

- **cfg2giua không đạt, không áp.** SECS cặp tăng +0,019 ± 0,005, qua ngưỡng +0,01. Nhưng CER tăng +0,7 ± 0,9 điểm, quá ngưỡng
  +0,5.
- **Mức tăng SECS nhỏ lại** so với lượt đầu (+0,029 → +0,019). Điều này thường gặp khi chọn cách tốt nhất trong sáu cách; Z2-2
  có là để bắt đúng trường hợp này.
- **CER:** trung vị thay đổi là 0; có 25 câu xấu đi, 11 câu tốt lên.
  - Phần lớn mức tăng trung bình nằm ở một câu nhiều số (000033, William_Whitehead). Cách web đã sai 26 %, CFG lên 73 %, dù
    audio của hai cách dài bằng nhau.
  - Bỏ câu này thì mức tăng chỉ còn +0,23 điểm. Nhưng luật đã viết trước, nên kết quả vẫn ghi là không đạt.
- **Theo người:** Mai_Phương +0,044, 50_Nghệ_Sĩ-45-Thanh Hang +0,023, ba người còn lại từ +0,002 đến +0,010.
- **Kết luận Z2:** không cách chỉnh lúc sinh nào đạt, zero-shot giữ cấu hình web. Cùng với Z1, Z1-3b và Z1-3c, cả chỉnh lúc
  sinh lẫn train thêm mô hình nền đều chỉ thêm được vài điểm % giống.

#### P4. Bộ độ dài nhìn cả cụm (chỉ khi luật 3 của P1 kích hoạt)

Bộ ước lượng mới cho C (conv giãn hoặc 2 lớp attention), train trên mô hình đóng băng (`chi_train`) 20 000 bước, cho cả v2
và 2b, mỗi bản khoảng 2 giờ (3,2 bước/s), ở cuối lần thuê; vẫn lấy mẫu ở T 1,0. **Luật:** qua rào luật 1 của P1 và thắng A/B
15 cặp, cả hai so với cùng mô hình dùng cách lấy độ dài đã chốt ở P1.

#### Việc mã nguồn và kiểm thử CPU

1. `tools_vi/synth_checkpoints.py` (`synthesise_rounded`) và `tools_vi/app.py` (`doc_van_ban`): K1, K2, seed theo câu, đệm
   câu ngắn, thẻ 2a, sinh hai lượt của 2b. Tham số mới thêm ở cả `synthesise`, `synth_checkpoints` và app. Hai thư mục
   `tools_vi/` (`matcha_prep/matcha_overlay/` và `_demo_moi/`) giữ y hệt.
2. `matcha_prep/vi_frontend.py`: đọc thẻ.
3. Overlay datamodule và `forward`: audio mẫu ngoài; nhãn và điều kiện của 2b.
4. Script: dựng val ngắn; MAS toàn bộ train; cắt clip ngắn; nhãn cao độ, năng lượng; đo P5; trang nghe đoán từ nhấn; ô đánh
   dấu mới cho trang A/B; filelist trộn (dự án × 2 + `train_thu.txt`) kèm md5; đo zero-shot cho luật 6 của P3
   (`tools_vi/sinh_audio_mau.py` thêm `--cach-do-dai`, `--seed-theo-cau`, `--khu-re`; `matcha_prep/danh_gia.py --audio-mau`
   thêm SECS ECAPA giữa câu sinh và audio mẫu).
5. Kiểm thử CPU trước khi đưa lệnh: tắt mọi cờ mới thì mel y hệt v1 cùng seed; không thẻ thì đầu ra y hệt; filelist không có
   cột mới thì batch y hệt (cả dòng PhoAudiobook trong dữ liệu trộn); 2b mới khởi tạo thì mel y hệt v1; vài bước train v2 và
   2b trên CPU cho loss hữu hạn.

#### Lần thuê (RTX 3090 24 GB, đĩa ≥ 400 GB, một lần, chưa có đối chứng)

| Việc | Giờ |
|---|---|
| Dựng máy; đẩy dữ liệu, clip ngắn, nhãn, 3 checkpoint, val_zs; kiểm thử | khoảng 1 |
| Tải PhoAudiobook (167 GB), dựng lại `data/pho_nen`, kiểm md5 `train_thu.txt`, ghép filelist trộn và `data/ct`; phần tải chạy song song với dựng máy | khoảng 1–2 (ước tính, tùy mạng) |
| Train tiếp mô hình nền 200k → 400k (thêm 27/11; kiểm dừng sớm ở 300k theo Z1-3c) | khoảng 30,5 |
| `pho_nen_c_moi` 50 000 bước, rồi `ct_abc_moi` 20 000 bước (thêm 27/11) | khoảng 8,6 |
| v2: 20 000 bước, đo v1 mới và 4 mốc song song (val 200, val ngắn, val_zs) | khoảng 4,2 |
| 2b: 20 000 bước, đo 4 mốc song song; kiểm vocoder trên mel v2 chạy cùng lúc | khoảng 4,2 |
| Đo nốt, gộp bảng, kéo về, so checksum | khoảng 1,5 |
| **Tổng** | **khoảng 52 (dừng sớm ở 300k: khoảng 28)** |
| Có điều kiện: tinh chỉnh tiếp HiFi-GAN (luật 5 của P3) | thêm khoảng 2 |
| Có điều kiện: P4 cho v2 và 2b (không cần: luật 3 của P1 không kích hoạt, 25/11) | thêm khoảng 4 |

Tốc độ lấy từ log 11/11: tinh chỉnh 1,3 bước/s khi đo song song; chỉ train bộ độ dài 3,2 bước/s.

**Không làm đợt này:** đổi CFG, temperature, số bước ODE ở chế độ chọn giọng (đã loại 18/11); train lại mô hình nền; cắt
đoạn ngắn từ PhoAudiobook; lọc clip hong_nhung; ranh giới từ và đặc trưng PhoBERT (chỉ xét sau P1 và 2b, nếu còn ngắt sai
giữa cụm); điều khiển cảm xúc; tự đặt chỗ nhấn.

**Kết quả.**

_23/11/2026, giai đoạn A, phần mã (chưa có số đo):_

- Mã: `tools_vi/synth_checkpoints.py` (K1, K2, seed theo câu, đệm câu ngắn, thẻ 2a, vocoder `hifigan_ft`), `tools_vi/app.py`
  (tham số `--cach-do-dai`, `--dem-cau-ngan`, `--seed`, `--phien-am-ngoai`; thẻ gõ trong ô văn bản), `matcha_prep/vi_frontend.py`
  (P2, thẻ; P2 đang tắt cho tới khi luật đạt), `matcha_prep/tu_dien_ngoai.tsv` (nháp 282 mục, 41 khóa in hoa, chờ duyệt),
  `dung_val_ngan.py`, `giai_doan_a.py`, `trang_nghe.py`, `do_giai_doan_a.sh`, `dong_goi_colab.py --giai-doan-a`, notebook
  Colab mục 9–10. Hai thư mục `tools_vi/` y hệt.
- Kiểm thử CPU đạt (`tools_vi/kiem_thu_giai_doan_a.py`):
  - tắt mọi tùy chọn mới thì mel y hệt bản cũ, cả hai chế độ;
  - seed lặp lại được;
  - K1 giữ tổng độ dài (489 so với 493 khung của trung bình 24 mẫu K0) và dao động giữa các seed nhỏ hơn hẳn (10 so với
    42 khung);
  - K2 chặn đúng mọi nhóm ngừng;
  - thẻ nhân đúng hệ số, ngừng đúng số giây;
  - đệm câu ngắn cắt đúng giữa khoảng ngừng.
- Frontend: kiểm thử 21/21. P2 trên 6 098 câu train + val (luật 1, phần kiểm thử, đạt): frontend tái tạo đúng IPA của dữ liệu;
  0 câu thuần Việt đổi IPA; sau P2 không còn từ espeak đọc bằng tiếng khác (trước P2: 17,0 % số câu có).
- val ngắn: 100 đoạn trong `data/matcha/val_ngan/` (35 / 35 / 30 đoạn 1–2 / 2–3,5 / 3,5–5 s tiếng nói; 71 kết thúc ở dấu
  phẩy, 29 ở dấu chấm; bỏ 3 clip vì số âm tiết không khớp căn chỉnh).
- Thẻ 2a: 30 câu (8 ngắt, 8 nhấn, 7 chậm, 7 nhanh) trong `data/matcha/giai_doan_a/the_2a.tsv`.
- Chạy thử script trên CPU, 1 câu mỗi giọng (`CHI_SINH=1 CPU=1 N=1 CACH=mau`): mọi lệnh sinh chạy được, tên thư mục khớp với
  `giai_doan_a.py`; `phan-tich` và `quyet` thử với dữ liệu giả.

_25/11/2026, giai đoạn A, lần đo đầu trên Colab T4 (còn tính câu có từ nước ngoài; `do_de_cuong/giai_doan_a/ket_qua_colab/`):_

- P1, luật 1 (rào), 200 câu, hiệu so với K0 [khoảng tin cậy 95 %]. Mức K0: lỗi mới 5,52 điểm, phong cách 85,5 %, ngừng thêm
  0,47 chỗ/câu, ngừng ở phẩy 80,1 %.
  - K1: lỗi mới −2,18 [−2,83; −1,54], độ dài 0,961, phong cách +7,0 điểm, ngừng thêm −0,12, ngừng ở phẩy +13,4 điểm
    [+10,1; +16,8]. Qua.
  - K2: lỗi mới +0,06 [−0,41; +0,53], độ dài 0,965, ngừng ở phẩy +9,0 điểm. Qua.
  - Thứ tự nghe: K1 rồi K2.
- Đệm câu ngắn (luật 4, phần số đo): không đạt ở cả ba cách lấy độ dài. Với K1: lỗi mới −1,33 [−2,98; +0,32], |tốc độ/thật −
  1| giảm 0,016.
- 2a, lỗi mới có thẻ − không thẻ (30 câu): K1 −0,44 [−1,46; +0,58], đạt; K0 +1,87 [+0,07; +3,67] và K2 +1,05 [−0,38; +2,49],
  không đạt.
- hong_nhung (tham khảo, 40 câu): K1 hạ lỗi mới từ 7,3 xuống 3,3 % (audio mẫu 000010) và từ 8,9 xuống 4,3 % (001414) so với
  K0. Tốc độ 0,9 đưa độ dài sinh/thật từ 0,92 lên 1,02 (000010); 001414 ở tốc độ 1,0 đã 1,02.
- Nghe A/B P1, K1 so với K0, 15 cặp: thắng 11, thua 2, hòa 2. Bỏ 2 cặp có từ nước ngoài (news_02_v2_000615 "anutin",
  news_01_v2_000179 "cuba"; K1 thắng cả hai): thắng 9, thua 2, hòa 2 trên 13 cặp. Dấu kéo dài, ngắt sai: K1 0 và 0, K0 0 và
  0 (cặp có dấu ngắt sai của K0 nằm trong 2 cặp bị bỏ); rè 1 ở mỗi bên. Theo luật 2: áp dụng K1. Luật 3: P4 không cần.
- P2 bỏ (xem P2): gỡ `--phien-am-ngoai`, phần P2 của `vi_frontend.py` (kiểm thử còn 15/15 ca), `tu_dien_ngoai.tsv`,
  `giai_doan_a.py p2-ab`. Thêm `giai_doan_a.py ds-tieng-anh`; `phan-tich` và `quyet` có `--bo-cau`. `phan-tich` in thêm bảng
  đối chiếu tính cả câu bị bỏ, phải khớp lần đo đầu: kiểm luôn việc chạy lại bằng Python của Colab. `quyet` không đòi nghe
  trang đệm câu ngắn hay chấm thẻ khi số đo đã không đạt, vì hai luật đó đòi đạt cả số đo lẫn nghe. Kiểm thử CPU của giai
  đoạn A vẫn đạt mọi mục. Lần chạy không lọc rút đúng các câu như trang nghe trên Colab. Lần chạy có lọc chỉ thay các câu có
  từ nước ngoài: P1 K1 2 cặp, thẻ 2a mẫu 6 và 7; trang đệm câu ngắn và trang hong_nhung không đổi.

_25/11/2026, giai đoạn A, chốt (số đo đã bỏ câu có từ nước ngoài; phân tích lại ở máy nhà trên bản chép từ Drive,
`do_de_cuong/giai_doan_a/khong_anh/`):_

- Bảng đối chiếu (tính cả các câu bị bỏ, chạy lại ở máy nhà với numpy 2) khớp hệt lần đo đầu ở mọi ô.
- P1, luật 1 (rào), 168 câu. Mức K0: lỗi mới 5,76 điểm, phong cách 82,7 %, ngừng ở phẩy 80,9 %.
  - K1: lỗi mới −2,52 [−3,21; −1,83], độ dài 0,961, phong cách +8,3 điểm [+3,8; +12,8], ngừng thêm −0,11, ngừng ở phẩy
    +13,8 điểm [+10,2; +17,3]. Qua.
  - K2: lỗi mới +0,19 [−0,34; +0,71], ngừng ở phẩy +9,1 điểm. Qua.
- Luật 2: áp dụng K1 (9–2–2 trên 13 cặp, ở trên). Luật 3: P4 không cần.
- Luật 4, đệm câu ngắn, 95 đoạn: với K1, lỗi mới −1,49 [−3,21; +0,23], |tốc độ/thật − 1| giảm 0,016. Số đo không đạt nên
  không bật, không cần nghe.
- 2a, 26 câu: với K1, lỗi mới −0,37 [−1,52; +0,78], đạt. Chấm 10 mẫu: 8 tự nhiên, 2 chấp nhận được (cần 7). Bật thẻ.
- hong_nhung: giữ audio mẫu 000010 và tốc độ 1,0, theo quyết định của nhóm; không làm A/B của luật 5. Số tham khảo với
  K1: 000010 lỗi mới 3,26 %, độ dài 0,92; 001414 lỗi mới 4,34 %, độ dài 1,02.
- Cấu hình web từ 25/11/2026: v1 `ct_abc` 19999 + HiFi-GAN ft050k, khử rè 0,00025, ID + audio mẫu, T 0,3, 10 bước ODE,
  độ dài K1, thẻ 2a, không đệm câu ngắn. App: `--cach-do-dai` mặc định `tb`; ô văn bản có gợi ý cách gõ thẻ, thêm một câu
  ví dụ có thẻ. Chạy thử trên CPU đúng đường sinh của web: 2 giọng, đầu ra hữu hạn.
- Giai đoạn A xong. Tiếp theo: giai đoạn B.

_25–26/11/2026, sau khi chốt giai đoạn A (chưa đo gì mới):_

- Gradio ra y hệt trang nghe: cùng seed, câu val không quá 250 ký tự cho wav giống từng mẫu (thử trên CPU). Câu đơn dài hơn
  250 ký tự bị app cắt ở dấu phẩy; đoạn đầu kết thúc bằng `,.` nên xuống giọng giữa câu, thêm 0,2 s im lặng. Clip train dài
  tới 357 ký tự. Đề xuất nâng ngưỡng cắt câu đơn lên 360 ký tự, giữ 250 cho việc gộp câu; chưa sửa.
- Zero-shot: môi trường demo thiếu `pyloudnorm`, nên audio mẫu tải lên chưa được đưa về −20 LUFS như dữ liệu train. Đã
  cài, độ to ổn. Nghe thử một câu: HiFi-GAN universal hơn BigVGAN v2, giữ universal + 0,02.
- Nhóm chọn giữ một mô hình cho cả hai chế độ: sửa P3, 2b, bảng mô hình cho web, việc mã nguồn và lần thuê (các chỗ ghi
  _Sửa 26/11/2026_ hoặc _thêm 26/11/2026_).

_26/11/2026, giai đoạn B, B1–B3 (`data/matcha/giai_doan_b/mas/`, `E:/Research/Matcha-TTS/data/doan_ngan/`):_

- MAS (`tools_vi/can_chinh_mas.py`, `ct_abc_step=019999`, ID + audio mẫu trong chính clip như lúc train; CPU, khoảng 17
  phút): 5 898 clip train (18,31 giờ, 242 131 âm tiết) và 200 clip val. Tổng số khung khớp mel ở mọi clip. 329 âm tiết
  (0,14 %) dài hơn 0,6 s. ll trung vị theo giọng từ −0,984 đến −0,955, thấp nhất −1,115; không thấy clip nào căn hỏng.
- So với MMS trên val (197/200 câu so được), sau khi bỏ khung lặng hai đầu âm tiết, |lệch| trung vị là 34 ms ở đầu âm tiết,
  45 ms ở cuối âm tiết, 55 ms ở cuối âm tiết trước dấu câu. Bản thô lệch 186 ms ở chỗ trước dấu câu, vì MAS dồn một phần chỗ
  ngừng vào âm tiết đứng trước.
- Đoạn ngắn (`matcha_prep/cat_doan_ngan.py`, CPU khoảng 1 phút): 5 097 đoạn từ 5 097 clip, 4,48 giờ.
  - 1 699 đoạn mỗi tầng độ dài.
  - 720 đoạn trọn câu, 4 377 đoạn đuôi câu (bắt đầu sau dấu phẩy).
  - Kết thúc: dấu chấm 5 051, chấm hỏi 45, chấm than 1.
  - Bỏ 801 clip: 767 không có đoạn hợp lệ (chủ yếu vì phần còn lại không đủ 3 s audio mẫu), 34 có số từ văn bản khác số từ
    IPA.
  - Dữ liệu dự án thành 5 898 + 5 097 dòng; trộn như P3 thì dự án chiếm 44,7 % số dòng.
- Kiểm tự động trên mọi đoạn:
  - không biên nào rơi vào khung có tiếng: 20 ms ở biên thấp hơn p99 của clip ít nhất 27 dB, trung vị 49 dB;
  - vùng audio mẫu không chồng lên đoạn;
  - mẫu âm y hệt clip gốc, trừ 10 ms fade;
  - lặng cuối trung vị theo giọng 66–128 ms, bằng clip thường.
- MAS chạy lại trên 513 đoạn rải đều (CPU):
  - ll của đoạn trừ ll của clip gốc: trung vị −0,010, p1 −0,097;
  - ranh giới âm tiết lệch trung vị 7 ms so với MAS trên clip gốc;
  - 36 đoạn có một ranh giới lệch trên 150 ms. 33 chỗ nằm ở chỗ ngừng trong đoạn. 3 chỗ ở biên đoạn, nhưng biên vẫn nằm
    trong khoảng lặng: hai lần MAS gán khác nhau phần ngay trước hoặc sau tiếng nói.
- B4, nghe kiểm 20 đoạn (4 mỗi giọng, `listen_kiem_doan_ngan/index.html`): nhóm nghe cả 20 đoạn, không đoạn nào cắt vào
  tiếng nói hay thừa, thiếu chữ. Đạt. Văn bản có vài lỗi chính tả từ ASR của clip gốc ("thình sự", "trồn"). Nhóm chấp nhận:
  đó không phải lỗi cắt, có sẵn trong dữ liệu train cũ, và mục tiêu đợt này là giọng giống hơn.

_26/11/2026, giai đoạn B, B5–B6 (`E:/Research/Matcha-TTS/data/p3/`):_

- B5, tách ID (`matcha_prep/dung_filelist_p3.py`, vài giây):
  - ID 1 = hong_nhung Người hàng xóm 981 clip, 906 đoạn; ID 7 = tập 1–4 663 clip, 617 đoạn.
  - ID 2 = manh_tuan chiến tranh 1 122 clip, 925 đoạn; ID 8 = Đàn Hương 695 clip, 521 đoạn.
  - val 200: hong_nhung 20 / 20, manh_tuan 6 / 34.
  - `filelists/du_an.txt` 21 990 dòng = (5 898 clip + 5 097 đoạn) × 2, md5 `cda73643c4bf5e6b4db1652dc6be88ab`;
    `filelists/val.txt` md5 `5ae29226acd7d687cdcbe3e6c7e7fc60`. So với filelist gốc chỉ cột ID đổi (1 280 dòng 1 → 7,
    1 216 dòng 2 → 8).
  - File trộn trên máy thuê = `du_an.txt` nối `train_thu.txt`: 49 180 dòng, dự án 44,7 %, md5 dự kiến
    `ac48d98d318bdc2d1e470438b72f8d2b` (tính từ bản `train_thu.txt` ở máy nhà, cùng md5 với THUE_MAY 11.3).
  - `InitWeights` thêm `hang_id`. Thử trên CPU với `ct_abc_step=019999`: chỉ các hàng đích đổi; không đặt `hang_id` thì nạp y
    hệt bản cũ; resume thì bỏ qua; cấu hình sai (đích trùng nguồn, ID rỗng, ngoài bảng) bị chặn.
- B6, nhãn 2b (`tools_vi/nhan_2b.py`). Thử trên CPU với 280 clip train rải đều, 200 val, 243 đoạn ngắn:
  - 88–95 % âm tiết có nhãn.
  - Mức trung vị theo thanh đúng thứ tự: huyền, hỏi, nặng dưới mức giọng; sắc, ngang, ngã trên. Như vậy ranh giới MAS khớp
    với F0.
  - Nhãn đoạn ngắn trùng clip gốc; 1 và 8 tiến trình ra y hệt; chạy tiếp sau Ctrl+C ra y hệt.
- B6, chạy đủ ở máy nhà (8 tiến trình, 109 s; `E:/Research/Matcha-TTS/data/p3/nhan_2b/`): `nhan.tsv` 11 195 dòng (5 898
  clip, 200 val, 5 097 đoạn), md5 `08d86b0f3d138f75dbaebca98a2a8873`.
  - Âm tiết có nhãn theo ID 0 / 1 / 2 / 3 / 4 / 7 / 8: 94,7 / 94,2 / 91,5 / 93,4 / 92,6 / 95,0 / 86,6 %, mọi ID trên 80 %.
    Âm tiết dài hơn 0,6 s: 0,04–0,24 %.
  - Mức giọng (nửa cung so với 100 Hz): ID 1 11,95, ID 7 10,87; ID 2 3,19, ID 8 −1,01. Hai bộ thu của manh_tuan lệch 4,2
    nửa cung, của hong_nhung 1,1, nên chuẩn hóa theo ID sau khi tách là cần.
  - Δ của `[nhấn]` theo ID và thanh: độ dài ×1,10–1,50, mức +1,4 đến +4,3 nửa cung, năng lượng +0,7 đến +4,7 dB, dải −1,1
    đến +2,7 nửa cung (thanh ngang +0,1 đến +0,5). Dải âm chỉ có ở ID 8, thanh huyền −1,1 và nặng −0,3. Có thể vì cuối thanh
    thấp của giọng nam trầm này hay bị thanh quản hóa, còn âm tiết được nhấn to và rõ hơn. Theo luật đã viết, giữ nguyên số
    đo.
- B7, P5 (`matcha_prep/do_p5.py`, CPU 29 s, `data/matcha/giai_doan_b/p5/`). Dùng lại wav và căn chỉnh MMS của đợt đo giai
  đoạn A: v1 cấu hình web (K1), mel thật qua HiFi-GAN ft050k, audio thật. 168 câu (bỏ 32 câu có từ nước ngoài), 7 015 âm
  tiết đo được ở cả v1 và vocoder. F0-RMSE tính lại trùng `am_tiet.tsv` của `do_de_cuong.py` ở 18 028/18 028 âm tiết. Sai
  số dáng (nửa cung), hiệu v1 − vocoder kèm khoảng tin cậy 95 % theo câu:

  | Thanh | n | Vocoder | v1 | Hiệu | Luật |
  |---|---|---|---|---|---|
  | ngang | 2 042 | 0,74 | 0,86 | +0,12 [+0,08; +0,16] | đạt |
  | huyền | 1 375 | 0,80 | 0,99 | +0,19 [+0,15; +0,23] | đạt |
  | sắc | 1 618 | 1,08 | 1,43 | +0,36 [+0,28; +0,43] | vượt |
  | hỏi | 632 | 0,97 | 1,20 | +0,22 [+0,14; +0,30] | đạt |
  | ngã | 322 | 1,38 | 1,86 | +0,48 [+0,32; +0,63] | vượt |
  | nặng | 1 026 | 1,02 | 1,36 | +0,33 [+0,27; +0,39] | vượt |

  - Theo luật: sắc, ngã, nặng ghi vào phần hạn chế của báo cáo, đề xuất embedding thanh, không làm đợt này. Ngang, huyền,
    hỏi ghi vào RQ2 là khác biệt ngữ điệu.
  - Mô tả thêm, không đổi luật:
    - Đường cao độ trung bình theo thanh của v1 (`duong_thanh.png`) khớp audio thật ngang vocoder: RMS lệch 0,07–0,34 nửa
      cung, vocoder 0,07–0,32. Biên độ của v1 lớn hơn audio thật một chút ở cả 6 thanh. Như vậy phần vượt là độ lệch dáng
      của từng âm tiết so với chính câu thật, không phải thanh bị méo. Trung vị cho cùng kết luận.
    - Theo giọng (mọi thanh): hong_nhung +0,38, hai giọng tin tức +0,28 và +0,30, hai giọng nam +0,09. Với hai giọng nam,
      sai số của chính vocoder đã là 1,22–1,57.
    - Mức (lệch trung bình âm tiết, phần ngữ điệu) lệch nhiều hơn dáng: 1,58 nửa cung, vocoder 0,73.

_26/11/2026, giai đoạn B, B8 phần train (chưa có số đo):_

- Mã overlay, hai cây giữ y hệt:
  - `matcha/data/text_mel_datamodule.py`, hai khóa mới, mặc định tắt:
    - `so_khung_audio_mau`: đọc cột 4, cắt 3 s ngẫu nhiên trong vùng của clip gốc;
    - `nhan_2b`: nhãn theo từ chuyển sang nhãn theo ký hiệu.
  - `MatchaTTS`: audio mẫu ngoài thay đoạn cắt trong câu, không che loss; khối `model.nhan_2b`, `dau_vao_2b`.
  - `TextEncoder`: lớp chiếu 2b khởi tạo 0, cộng trước `proj_m`, sau chỗ lấy đầu vào bộ độ dài.
  - `get_losses`; `InitWeights` chấp nhận checkpoint chưa có 2b.
  - Config `model.nhan_2b`; `experiment=p3_v2` và `p3_2b`: khởi tạo `~/nen/ct_abc_step=019999.ckpt`, `hang_id {7: [1], 8:
    [2]}`, phần còn lại kế thừa `ct_abc`.
- Kiểm thử CPU (`tools_vi/kiem_thu_p3.py`, 106 s, mọi mục đạt):
  - Datamodule không đặt khóa mới cho mẫu và batch y hệt bản gốc, kể cả dòng có cột 4. Bật khóa mới, dòng không có cột 4
    và không có nhãn (như PhoAudiobook) vẫn y hệt.
  - Audio mẫu ngoài: 5 097/5 097 vùng đủ 259 khung, không chồng lên đoạn. Đoạn cắt nằm trong vùng, kể cả vị trí cuối.
  - Nhãn: tách từ trùng `tu_ipa` ở 11 195/11 195 dòng; 94,0 % ký hiệu trong từ có nhãn; dấu cách, dấu câu, trống hai đầu
    từ không có nhãn.
  - `InitWeights`: v2 và 2b nạp v1; chỉ hàng 7, 8 đổi (= hàng 1, 2); lớp chiếu 2b bằng 0.
  - 2b mới khởi tạo cho mel y hệt v2 cùng seed (có nhãn hay không), và loss train y hệt v2 cùng seed.
  - Audio mẫu ngoài:
    - cờ toàn 0 thì y hệt không truyền;
    - cờ 1 thì encoder nhận đúng đoạn ngoài và không che loss;
    - clip thường vẫn che đúng 259 khung.
  - Nhãn không vào bộ độ dài:
    - lớp chiếu khác 0 thì đổi nhãn làm mu đổi, đầu vào bộ độ dài y hệt;
    - gradient của loss độ dài tới lớp chiếu bằng 0;
    - bỏ ngẫu nhiên giữ 0,406 số ký hiệu có nhãn (kỳ vọng 0,4), cả từ cùng một quyết định.
  - 2 bước train trên CPU mỗi bản: loss hữu hạn, lớp chiếu 2b khác 0 sau bước đầu.
  - Compose Hydra `p3_v2`, `p3_2b`: khóa đúng, phần còn lại như `ct_abc`; instantiate được datamodule, model, `InitWeights`.
_26/11/2026, giai đoạn B, B8 phần sinh, B9, B11, B12 (xong; sẵn sàng thuê, chưa có số đo):_

- Sinh hai lượt của 2b (`tools_vi/hai_luot.py`; `synth_checkpoints.py --hai-luot`; số đo từng từ có thẻ ghi vào
  `hai_luot.tsv`):
  - Lượt 1 đo bằng đúng các hàm của `nhan_2b.py`.
  - `[cao x]`, `[thấp x]` đã có trong lõi; frontend và app làm ở giai đoạn D, khi biết 2b có lên web không.
- Zero-shot (P3 luật 6):
  - `sinh_audio_mau.py` thêm `--cach-do-dai`, `--seed-theo-cau`, `--khu-re`;
  - `danh_gia.py --audio-mau` thêm SECS ECAPA giữa câu sinh và audio mẫu (cột `secs_ecapa`).
- Đo trên máy thuê:
  - `matcha_prep/do_p3.sh`, ba lệnh: `moc` đo một mốc, `cho` tự đợi và đo mốc mới, `quyet` gộp bảng rồi áp luật;
  - `matcha_prep/giai_doan_c.py`: `tao-the-2b`, và `phan-tich` cho phần số đo của P3-1, 2, 4, 5, 6 và 2b-1, 2;
  - `data/matcha/giai_doan_b/the_2b.tsv`: 168 câu val 200 (bỏ 32 câu có từ nước ngoài), mỗi câu một `[nhấn]` theo luật chọn từ
    của thẻ 2a, md5 `5add17d2545c31af743b73b8b2373ade`.
- Sổ tay: THUE_MAY mục 13. `requirements_rental.txt` thêm parselmouth.
- _Chi tiết thêm 26/11/2026, trước khi đo:_
  - v1 được sinh và đo lại trên máy thuê bằng cùng đường đo, làm mốc so của mọi luật (không dùng số Colab của giai đoạn A).
  - val 200 đo với ID gốc 0–4 và audio mẫu của web, như v1. Chọn ID 1/7, 2/8 vẫn theo luật 3 ở giai đoạn D.
  - val_zs không bỏ câu: so theo cặp với v1 trên cùng câu.
  - P3-5: HiFi-GAN universal + 0,00025 sinh trên cùng mel (cùng seed) với bản ft.
  - Khớp điều khiển của 2b:
    - mẫu số là các từ được nhấn có nhãn ở lượt 1 (Δ đã được yêu cầu); từ không đo được ở lượt 2 tính là không khớp;
    - lượt 1 của 2b so với mốc v2 đã chọn, chưa có mốc đó thì so với v1;
    - từ không đo được ở lượt 1 chỉ được kéo dài, không nhận Δ mức, dải, năng lượng; dải đích không âm.
- Kiểm thử CPU (B11):
  - `tools_vi/kiem_thu_p3.py` thêm mục 10–11, đủ 11 mục đạt. Mục 10: đo lúc sinh trên audio thật với độ dài MAS cho đúng nhãn
    `nhan.tsv` ở 20 clip của 7 ID (ranh giới và ô trống trùng tuyệt đối, giá trị lệch tối đa 0,01 do làm tròn hai lần).
  - `do_p3.sh moc` chạy thử trên CPU (`CHI_SINH=1 N=1`) với v1 và hai checkpoint v2, 2b giả: mọi đường sinh chạy, tên thư
    mục khớp mẫu của `giai_doan_c.py`.
  - Với mô hình 2b chưa train, mức đo ở lượt 2 gần như không đổi, nên khớp điều khiển không tự "đạt".
  - `danh_gia.py --audio-mau` có SECS ECAPA chạy trên CPU. Ba điều kiện cho số y hệt nhau, đúng vì v2, 2b giả cùng trọng
    số với v1.
  - `giai_doan_c.py phan-tich` trên số đo thật của giai đoạn A, đổi tên theo mẫu P3 (K0 làm "v2", K1 làm v1): hiệu lỗi
    mới +2,52 [+1,83; +3,21] trên 168 câu, đúng bằng số giai đoạn A đã báo (K1 − K0 = −2,52 [−3,21; −1,83]).
- B10 (trang nghe) chuyển sang đầu giai đoạn D: cần checkpoint, sinh trên CPU sau khi kéo về.
- Giai đoạn B xong 26/11/2026. Tiếp theo: thuê máy theo THUE_MAY mục 13.

### 3.8. Đề xuất: bước tiến vượt bậc cho zero-shot (_viết 03/12/2026; nhóm chọn làm G1 trước_)

_Trạng thái 03/12/2026: nhóm chọn làm G1 trước, gồm H1 cùng phần rẻ của H3 (ghép câu cùng người, audio mẫu dài thay đổi,
tăng cường, EMA). H2 tùy kết quả G1; H4 làm sau cùng. Mã G1 xong và đã kiểm CPU (3.8.5). Luật G1 ghi trước khi đo (3.8.4).
Chưa thuê máy; lệnh ở `matcha_prep/THUE_MAY.md` mục 15. Mô hình và web hiện tại giữ nguyên cho đến khi các cổng đạt._

_Trạng thái 07/12/2026: **G1 không đạt**: H1 kém mô hình nền 0,023 SECS. Phép kiểm sau G1 cho thấy decoder không lấy giọng từ
mel cho sẵn, vì encoder đã có sẵn giọng (3.8.4). Thay nhánh H1b của luật bằng **G1 lần 2, "H1 buộc"**: mẫu có mel cho sẵn thì
encoder không nhận audio mẫu. Có cổng sớm ở 20k–30k bước. Luật ghi trước khi train (3.8.4). Mã xong và đã kiểm CPU (3.8.5).
Lệnh ở `THUE_MAY.md` mục 16. Phần chuẩn bị H2 (nguồn, giấy phép) làm song song. Mô hình và web hiện tại giữ nguyên._

_Rà soát 07/12/2026: chưa thuê máy. Trước hết đo **mốc tham chiếu** (F5 tiếng Việt, chỉ để đo, không thuê máy), có điểm dừng.
Sau đó một lần thuê với ba thử nghiệm ngắn có cổng sớm (H1 buộc là một trong ba), rồi mới tới H2 (3.8.4, phần "Lộ trình sau
rà soát")._

_08/12/2026: mốc tham chiếu đạt 98 %, nên làm bước 2 đầy đủ. Luật bước 2 đã ghi (3.8.4). Mã của ba thử nghiệm xong và đã kiểm
CPU (3.8.5). Lệnh ở `THUE_MAY.md` mục 17. Tiếp theo: một lần thuê máy._

_11/12/2026: bước 2 và bước 3 không đạt. Phân tích lại số đo cho thấy giới hạn chính là cỡ mô hình và quy mô dữ liệu, nhưng
có một phần sửa được: dấu vết giọng máy chung cho mọi câu sinh. Nhóm đồng ý làm **vòng chẩn đoán** (không thuê máy, sinh ở
nhà, đo trên Colab) trước khi chọn hướng. Luật ở 3.8.4, mã và kiểm thử ở 3.8.5._

_11/12/2026, kết quả vòng chẩn đoán (3.8.4):_
- _Câu 1 đạt: zero-shot sinh như P-Flow (T 1,0, CFG w 2 nhánh mu_tb) cho SECS +0,026, % giống 55 → 61 trên 25 người, thắng A/B
  9–0–1. Đã áp vào chế độ zero-shot của web._
- _Câu 2: bỏ hướng vocoder zero-shot._
- _Câu 3: thiếu khái quát sang người lạ (D = +17 điểm). Đòn bẩy còn lại là H2 lớn (hàng nghìn giọng), cộng cỡ mô hình nếu muốn
  vượt mức của người đã gặp._
- _Chờ nhóm chọn: làm H2 lớn, hay khép lại phần cải thiện zero-shot._
- _Cùng ngày, phân tích độ phủ giọng (3.8.4): zero-shot của mỗi người lạ phụ thuộc mạnh vào giọng train gần nhất (Spearman
  +0,72). V không tăng vì quá nhỏ (ước +0,007, khớp số đo). H2 lớn ước tăng +0,03 đến +0,06 SECS (cận trên lạc quan), chủ yếu
  cho giọng lạ; giọng phổ biến như giọng thử của nhóm thì bị giới hạn bởi cỡ mô hình._
- _Cùng ngày, nhóm chốt: chỉ dùng Matcha (không chuyển sang F5); việc duy nhất bây giờ là đưa zero-shot lên ≥ 80 % giống (đích
  G3: val_zs; web mới đang 68 %, cần khoảng +0,057 SECS). Tra cứu chi tiết ở `docs/NGHIEN_CUU_ZERO_SHOT.md`. Đề xuất một lần
  thuê với hai thử nghiệm: Z3-A là vocoder zero-shot GTA (mở lại hướng 2, vì SC-GlowTTS tăng +0,02 đến +0,05 cho người chưa
  gặp); Z3-B là loss căn chỉnh giọng TLA-SA (+0,028 trên decoder U-Net dựng từ khối Matcha, LibriTTS). Chờ nhóm đồng ý._
- _12/12/2026: nhóm đồng ý làm Z3, một lần thuê, có dừng sớm. Luật ghi ở 3.8.4, phần "Bước Z3", trước khi viết mã. Z3-0
  (sway sampling) làm trước ở nhà. Tiếp theo: viết mã, kiểm CPU, runbook THUE_MAY mục 19._
- _Cùng ngày: mã Z3 xong, kiểm CPU đạt cả 9 mục (`tools_vi/kiem_thu_z3.py`; bảng ở 3.8.5); runbook máy thuê ở
  THUE_MAY mục 19. Z3-0 chạy ở nhà. Tiếp theo: nhóm thuê máy cho Z3-A, Z3-B._
- _Cùng ngày: Z3-0 không đạt. Sway −1 không đổi độ giống (Δ SECS +0,000 ± 0,001 với 10 bước, +0,001 ± 0,001 với
  16 bước; CER không đổi), dù audio đổi thật. Web giữ nguyên. Chỗ kém không nằm ở bộ giải ODE; còn Z3-A, Z3-B._
- _13/12/2026: thuê máy cho Z3 (máy đầu GPU báo `ERR!`, đổi máy). Trích ResNet đo trên máy thuê: 2 000 câu mất 0,6 phút,
  ước khoảng 83 phút cho 275 804 câu (dưới ngưỡng 3 giờ) → vector đích là ResNet như luật, không dùng x-vector._
- _Cùng ngày: dừng sớm A1 báo train tiếp (vocoder zero-shot 10k: Δ SECS ECAPA +0,006 ± 0,007, vừa qua ngưỡng +0,005;
  val_zs 0,689 → 0,710, tức 72 %). Tăng không đều theo người (15/25 người tăng). Vocoder train tiếp tới 50k để xét luật A2._
- _14/12/2026: dừng sớm B1 báo train tiếp. S20 − K20 = +0,011 ± 0,005 SECS ECAPA, 18/25 người tăng; val_zs của S20 0,717
  (74 %). K và S train tiếp tới 50k để xét luật B2._
- _Cùng ngày: A2 không đạt. Vocoder zero-shot 50k: +0,011 ± 0,006, dưới mức +0,02; không ổn định theo người. Z3-A dừng,
  web giữ universal. Còn Z3-B (luật B2)._
- _Cùng ngày: nhóm bỏ K 50k (dừng K giữa chừng). Luật B2 sửa trước khi đo thành S50 − nền 400k (3.8.4); mã ở
  `matcha_prep/zs_z3.py`. Máy chỉ còn train S tới 50k, rồi chuỗi `ct_z3` nếu B2 đạt._
- _Cùng ngày: B2 không đạt. S50 − nền 400k = +0,016 ± 0,006 SECS ECAPA (dưới +0,02), 20/25 người tăng, val_zs 74 %.
  Loss căn chỉnh giọng có tác dụng thật (K20 − nền chỉ +0,002) nhưng nhỏ và gần như dừng sau 20k. Không dựng `ct_z3`, web
  giữ nguyên, trả máy. Z3 kết thúc: không phần nào đạt, nên không có vòng ghép; zero-shot của web vẫn 68 %. Bước tiếp theo
  luật là train lại mô hình nền với nhiều người nói hơn và audio mẫu 3–10 s; luật ghi sau._
- _Cùng ngày, nhóm chốt: tạm chấp nhận zero-shot hiện tại (web 68 %, tốt nhất đo được 74 % với loss căn chỉnh giọng) và ghi
  là kết quả thí nghiệm, kèm giới hạn về dữ liệu và tài nguyên so với các hệ khác. Không train lại mô hình nền. Quay lại mục
  tiêu chính: thêm style và giọng đích cho demo (mục 4)._

#### 3.8.1. Mục tiêu và giới hạn

- **Mục tiêu:**
  - Zero-shot đạt ≥ 80 % giống (SECS cặp khoảng 0,75) trên val_zs. Mức hiện tại là 63 ± 4 % (Z2-2, 100 câu).
  - CER không quá audio thật + 1 điểm.
  - Chế độ chọn giọng không kém đi.
- **Giữ nguyên:**
  - Một mô hình Matcha lai ID + audio mẫu, hai chế độ (chọn giọng, zero-shot).
  - 5 giọng đích và phong cách của chúng.
  - Cấu hình mel, thống kê mel và bảng ký hiệu (`QUY_UOC.md`).
- **Không dùng:**
  - Mô hình đổi giọng (VC) bên ngoài.
  - Thay bằng một mô hình lớn có sẵn.
  - Học giọng mới từ vài phút audio.

#### 3.8.2. Chẩn đoán: hai chỗ nghẽn

| Đã thử | Kết quả | Cho thấy |
|---|---|---|
| Train mô hình nền 200k → 400k bước (Z1-3b, Z1-3c) | SECS cặp +0,016, đường học chậm lại | Đã học gần hết những gì 710 người dạy được |
| Audio mẫu 6 s thay 3 s (Z1) | −0,004 | Thông tin giọng thêm vào không tới được decoder |
| Sinh 8 bản, giả sử chọn đúng bản tốt nhất (Z2) | +0,023 | Các lần sinh gần như giống nhau; thiếu hụt có hệ thống, không do ngẫu nhiên |
| CFG ở đoạn giữa, 100 câu mới (Z2-2) | +0,019 | Khuếch đại tín hiệu giọng chỉ được ít, vì tín hiệu yếu từ gốc |
| Sửa đổi A (vector giọng vào mọi khối decoder) | `ct_abc` − nền 200k: −0,012 | Một vector trung bình không mang đủ chi tiết âm sắc |
| Chế độ chọn giọng | 5 giọng đích được đánh giá ổn | Decoder đủ sức khi có thông tin giọng |

Hai chỗ nghẽn:

1. **Đường đưa giọng.** Audio mẫu chỉ vào bộ mã hóa văn bản, rồi bị nén vào μ. Decoder, khâu tạo ra âm thanh, không thấy
   từng khung của audio mẫu.
2. **Dữ liệu.** Mô hình chỉ học từ 710 người nói, trong khi các hệ zero-shot mạnh học từ hàng nghìn người.

#### 3.8.3. Bốn hướng

**H1. Decoder nhận thẳng mel của audio mẫu.**

- **Ý tưởng.** Đặt mel của audio mẫu ngay trước phần cần sinh, làm điều kiện cho decoder, để decoder sinh tiếp bằng đúng
  giọng đó.
  - Đây là cách các hệ zero-shot dùng flow matching đang làm: Voicebox [35], F5-TTS [36] và CosyVoice [37].
  - Bộ sinh mel của CosyVoice phát triển từ mã decoder của Matcha-TTS.
  - Decoder của Matcha gốc có sẵn đầu vào `cond` nhưng chưa dùng.
- **Thay đổi mô hình.**
  - Decoder nhận thêm 80 kênh "mel cho sẵn": ở vùng audio mẫu là mel thật (đã chuẩn hóa), ở vùng cần sinh là 0.
  - Trọng số của 80 kênh mới khởi tạo bằng 0. Lúc đầu mô hình chạy y hệt bản cũ, nên nạp được từ mô hình nền 400k.
  - Loss flow matching chỉ tính trên vùng cần sinh.
  - Nhánh audio mẫu ở bộ mã hóa (kiểu P-Flow) và nhánh ID giữ nguyên.
- **Lấy mẫu khi train** (đã cài, `data.tien_to`):
  - 50 % số mẫu không có mel cho sẵn, để mô hình vẫn chạy khi không có audio mẫu và CFG vẫn dùng được.
  - 25 %: đoạn đầu dài 20–50 % của chính câu làm mel cho sẵn, tối thiểu 3 s; phần cần sinh tối thiểu 2 s.
  - 25 % (H3): ghép một câu khác của cùng người làm mel cho sẵn, chỉ tính loss trên câu sau. Câu PhoAudiobook đều dài
    10–15 s, nên câu ghép dài 20–25 s; trần 25 s, batch 16 thay vì 32 để bộ nhớ GPU không vượt mô hình nền.
  - Nhánh audio mẫu ở bộ mã hóa vẫn lấy cửa sổ 3 s, cắt trong vùng mel cho sẵn.
- **Khi sinh, chế độ zero-shot.**
  - Audio mẫu (3–10 s) được PhoWhisper chép lời. Chuỗi âm vị đưa vào là [lời của audio mẫu ; câu cần đọc].
  - Độ dài âm vị của phần audio mẫu lấy bằng MAS trên chính audio mẫu. Độ dài của phần câu cần đọc lấy từ bộ độ dài (K1).
  - Decoder sinh cả chuỗi, có mel cho sẵn ở phần đầu, rồi cắt bỏ phần audio mẫu.
- **Khi sinh, chế độ chọn giọng.** Dùng ID cộng audio mẫu cố định của giọng (đã có lời), cùng cách như trên. Nếu rào G4 cho
  thấy chỉ dùng ID thì tốt hơn, dùng chỉ ID.
- **Chi phí khi dùng.** Mỗi đoạn văn bản phải sinh thêm phần audio mẫu 3–10 s, nên tốn thêm thời gian sinh tương ứng.
- **Phương án dự phòng H1b.** Decoder chú ý tới từng khung mel của audio mẫu qua cross-attention, đặt cạnh khối attention sẵn
  có, phần ra khởi tạo bằng 0. Cách này không cần lời của audio mẫu. Chỉ làm nếu H1 không đạt G1.

**H2. Tăng số người nói lên vài nghìn.**

- **Ý tưởng.** Độ giống với người chưa gặp tăng theo số người nói lúc train [24, 27].
  - Nhánh audio mẫu học từ chính câu nên không cần nhãn người nói. Dữ liệu tự nhiên chỉ cần mỗi đoạn do một người đọc và có
    lời.
  - Đoạn không có nhãn người nói dùng ID rỗng.
- **Đích.** ≥ 3 000 người, 2 000–3 000 giờ sau lọc. Tách riêng 50 người mới làm tập dev zero-shot (không train), vì val_zs
  chỉ có 5 người.
- **Nguồn ứng viên.** Kiểm giấy phép trước khi tải. Chỉ dùng nguồn có giấy phép nghiên cứu hoặc đã xin phép, không phát hành
  dữ liệu hay mô hình.

| Nguồn | Quy mô công bố | Nhãn người nói | Ghi chú |
|---|---|---|---|
| PhoAudiobook [3] | 941 giờ, 735 người | có | đang dùng |
| viVoice [33] | 1 016 giờ | theo kênh YouTube | đã có lời |
| VieSpeaker [42] | hơn 900 giờ, 4 715 người | có | bộ nhận dạng người nói, cần ASR |
| VoxVietnam [43] | nhiều thể loại | có | bộ nhận dạng người nói, cần ASR |
| ViMD [5] | khoảng 100 giờ, 63 tỉnh | — | đa dạng vùng miền |
| Bud500, VIVOS, Common Voice | — | — | bổ sung, cần tra cứu thêm |
| Kênh sách nói, podcast có xin phép | — | có | quy trình hiện có |

- **Quy trình.** Dựa trên quy trình dữ liệu hiện có (chương 3 của báo cáo), thêm các bước lọc cho dữ liệu tự nhiên theo
  Emilia [38]:
  1. Tải dữ liệu, ghi sổ nguồn và giấy phép.
  2. Tách nhạc nền bằng Demucs [23] cho nguồn có nhạc.
  3. Cắt đoạn 5–15 s tại chỗ ngừng.
  4. Kiểm mỗi đoạn chỉ một người nói: ECAPA nhất quán trong đoạn; bỏ đoạn có hai người nói cùng lúc.
  5. Tạo lời bằng Whisper-large-v3 [22] và PhoWhisper-large [7]. Chỉ giữ đoạn mà hai ASR khớp nhau (CER giữa hai ASR ≤ 0,10
     như hiện tại); chuẩn hóa văn bản, chuyển sang IPA.
  6. Lọc chất lượng âm bằng DNSMOS P.835 [39]. Ngưỡng chốt sau khi xem phân bố trên 1 000 đoạn mẫu, trước khi lọc toàn bộ.
  7. Chống rò rỉ: so ECAPA với người của val_zs, PAB-U và tập dev mới. Ai giống quá ngưỡng (đặt như bước gán giọng
     `pho_b6_gan_giong.py`) thì bỏ khỏi tập train.
  8. Lập thẻ dữ liệu: số giờ, số người, phân bố giới, vùng, thể loại.
- **Giữ quy ước hiện tại.**
  - Không đổi cấu hình mel.
  - Câu có từ nước ngoài vẫn giữ trong train (để mô hình tự học), nhưng bỏ khỏi tập đo.
  - Ký hiệu IPA mới chỉ được thêm vào cuối bảng ký hiệu.

**H3. Cách huấn luyện nhắm vào zero-shot.**

- **Audio mẫu lấy từ câu khác** của cùng người khi có nhãn, cho khớp với lúc dùng thật. Không có nhãn thì lấy từ chính câu.
- **Độ dài audio mẫu thay đổi,** 3–15 s ở mel cho sẵn của decoder. Nhánh bộ mã hóa giữ cửa sổ 3 s như mô hình nền.
- **Tăng cường chỉ trên audio mẫu, câu đích giữ sạch.**
  - Thêm nhiễu từ MUSAN [40].
  - Thêm tiếng vang bằng đáp ứng xung phòng mô phỏng [41].
  - Lọc tần số để giả micro rẻ tiền.
  - Mục đích: mô hình không chép lại đặc điểm phòng thu, và chịu được audio thu ở nhà (Z1: file nam chỉ đạt chỉ số 55, so
    với 72 của val_zs).
- **Bỏ ngẫu nhiên ID, audio mẫu, μ** như hiện tại, để vẫn dùng được CFG.
- **Lưu thêm trung bình trượt của trọng số (EMA)** và dùng bản này khi đo và sinh. Lần train nền trước dùng tốc độ học cố
  định, không có EMA, nên các mốc dao động.
- **Cỡ mô hình.** Trước hết giữ cỡ hiện tại (21 triệu tham số), train tiếp trên dữ liệu mới. Mô hình lớn hơn (dự kiến 60–100
  triệu, decoder và bộ mã hóa rộng hơn) chỉ làm khi bản cùng cỡ chưa đạt và đường học vẫn đang lên (G3).
- **Tùy chọn: vector người nói làm điều kiện phụ,** lấy từ một mô hình nhận dạng người nói học trên hàng nghìn người, như
  CosyVoice [37]. Trước đây cách này bị bỏ vì khi là đường đưa giọng duy nhất thì kém audio mẫu (P-Flow: 0,373 so với 0,544;
  mục 11). Ở đây nó chỉ bổ sung cho audio mẫu.

**H4. Vocoder học lại.**

- HiFi-GAN khởi tạo từ bản universal, học trên mel thật của dữ liệu mới.
- Sau đó tinh chỉnh trên mel GTA do mô hình mới sinh ở chế độ zero-shot cho nhiều người. Giữ riêng một nhóm người không cho
  vocoder học, dùng để chọn mốc.
- Chọn giọng: so với ft050k. Dùng chung một vocoder cho hai chế độ nếu không kém.

#### 3.8.4. Các bước và cổng

Luật của mọi cổng được ghi vào mục này trước khi đo.

| Bước | Việc | Cổng |
|---|---|---|
| 0 | Nhóm quyết; ghi luật chi tiết và runbook THUE_MAY (xong 03/12/2026: luật G1 dưới đây, `THUE_MAY.md` mục 15) | — |
| 1 | Viết mã H1, kiểm thử CPU (xong 03/12/2026); thuê máy thử H1 trên PhoAudiobook (710 người) | G1 (không đạt, 07/12/2026) |
| 1b | H1 buộc: encoder không nhận giọng khi có mel cho sẵn (mã xong 07/12/2026); thuê máy, có cổng sớm | G1 lần 2 |
| 2 | Dựng dữ liệu H2, làm song song với bước 1 | G2 |
| 3a | Cùng cỡ mô hình: train tiếp mô hình của G1 trên dữ liệu mới, theo H3 | G3 |
| 3b | Chỉ khi 3a chưa đạt mà đường học còn lên: mô hình lớn hơn, train từ đầu | G3 |
| 4 | Bộ độ dài flow trên nền mới, tinh chỉnh 5 giọng đích theo công thức `ct_abc` | G4 |
| 5 | Vocoder H4 | G5 |
| 6 | Web (tab zero-shot chép lời audio mẫu, nhận audio mẫu dài), khảo sát nghe, cập nhật báo cáo | G6 |

**G1. Thử H1 cùng phần rẻ của H3 trên 710 người** (_luật ghi 03/12/2026, trước khi đo; mã đo `matcha_prep/zs_h1.py`_)

- **Train** (`configs/experiment/pho_nen_h1.yaml`, lệnh ở `THUE_MAY.md` mục 15):
  - Nạp chỉ trọng số của mô hình nền 400k (`pho_nen_step=399999`). Optimizer mới, tốc độ học 1e-4 cố định như mô hình nền.
    Kênh mel cho sẵn khởi tạo 0, nên bước đầu y hệt mô hình nền.
  - Train 100 000 bước trên PhoAudiobook đầy đủ (`data/pho_nen`, 710 người), batch 16.
  - Mẫu train như mục H1 ở trên: 50 % không mel cho sẵn, 25 % đoạn đầu của chính câu, 25 % ghép câu khác cùng người.
  - Tăng cường chỉ trên vùng mel cho sẵn, với xác suất 0,5:
    - nhiễu MUSAN (phần noise), SNR 10–30 dB;
    - tiếng vang mô phỏng phòng nhỏ và vừa, xác suất 0,5;
    - lọc tần số, xác suất 0,3.
  - EMA của trọng số, hệ số 0,9999. Đo bằng bản EMA ở các mốc 25k, 50k, 75k, 100k.
  - Trước khi train, `tools_vi/chay_thu_h1_gpu.py` chạy batch nặng nhất (16 câu ghép gần 25 s) để đo bộ nhớ GPU. Nếu phải
    giảm batch thì ghi lại cùng kết quả; luật không đổi.
- **Đo.**
  - Tập đo: 125 câu val_zs của 5 người chưa gặp, bỏ câu có từ nước ngoài.
  - Cùng câu, cùng file nguồn audio mẫu, cùng seed như Z1 và Z2. Mọi cách sinh chạy trên cùng một máy.
  - Cấu hình sinh: ID rỗng, K1, T 0,3, 10 bước, HiFi-GAN universal, khử rè 0,02.
  - Số đo như Z1: SECS cặp (ECAPA), % giống, CER (PhoWhisper-medium). Khoảng tin cậy 95 % tính theo câu.
- **Phép so của luật,** theo cặp câu:
  - Đối chứng là mô hình nền 400k, dùng audio mẫu 3 s đúng thiết kế của nó; Z1 đã cho thấy nó không dùng được audio mẫu dài
    hơn.
  - Mô hình H1 mốc 100k (bản EMA) dùng cả câu nguồn audio mẫu (5–15 s) làm mel cho sẵn, với lời có sẵn trong dữ liệu. Lời
    này cũng do ASR tạo, giống lúc dùng thật.
- **Đạt** khi đủ hai điều kiện:
  - Δ SECS cặp trung bình ≥ +0,05 và cận dưới của khoảng tin cậy > 0;
  - Δ CER trung bình ≤ +1,0 điểm.
  - Lý do chọn ngưỡng:
    - +0,05 gấp đôi mọi cách đã thử.
    - 100 000 bước train thêm tự nó chỉ mang lại khoảng +0,016 (Z1-3c), nên không cần bản đối chứng train thêm.
- **Đo phụ, không xét luật:**
  - H1 ở 25k, 50k, 75k: đường học.
  - H1 100k chỉ lấy các từ trong cửa sổ 3 s của encoder làm mel cho sẵn. Phép so này tách phần lợi do "decoder nhận thẳng
    mel" khỏi phần lợi do "audio mẫu dài hơn".
  - H1 100k không có mel cho sẵn: kiểm mô hình vẫn chạy như cũ khi không có lời của audio mẫu.
  - Web hiện tại (`ct_abc`): tham chiếu.
  - Hai audio thu ở nhà: lời chép bằng PhoWhisper-large, sửa tay nếu sai; so với chính audio mẫu, vì không có câu thật.
- **Bản chỉ có H1** (`pho_nen_h1_thuan.yaml`: không ghép câu, không tăng cường) có sẵn cấu hình, nhưng không chạy trong lần
  thuê G1. Chỉ chạy khi cần tách phần đóng góp của H3.
- **Sau G1:**
  - Đạt: H1 vào mô hình nền mới.
  - Tăng nhưng dưới +0,05: vẫn giữ H1 vì chi phí thấp; H2 thành hướng chính.
  - Không tăng (cận trên ≤ 0): bỏ H1, thử H1b trong một lần thử riêng với cùng cổng.

**Kết quả G1 (đo 07/12/2026): không đạt, kém mô hình nền.** Số đo ở `do_zs_h1/bao_cao_g1.md`.

| Cách sinh (H1, bản EMA) | Δ SECS cặp so với nền 400k |
|---|---|
| 100k, cả câu làm mel cho sẵn (cách của luật) | −0,023 ± 0,008 |
| 100k, 3 s làm mel cho sẵn | −0,015 ± 0,006 |
| 100k, không mel cho sẵn | −0,016 ± 0,006 |
| 25k, 50k, 75k, cả câu | −0,024; −0,026; −0,028 |

CER không tăng (1,5 % so với 1,7 % của nền). Cận trên ≤ 0, nên theo luật rơi vào nhánh "không tăng".

**Chẩn đoán sau G1** (07/12/2026, trên CPU). Mô hình đoán lại câu thật như lúc train; đo loss trên câu đích, mỗi lần chỉ đổi
một điều kiện. Script `matcha_prep/kiem_dung_tien_to.py`; kết quả `do_zs_h1/kiem_dung_tien_to.json`, `cong_som_g1_*.json`.

- **Decoder có dùng mel cho sẵn, nhưng không lấy giọng từ đó.**
  - Mel cho sẵn của người khác giảm loss gần bằng mel của đúng người: −3,1 % so với −3,2 %.
  - Phần lợi nhờ đúng giọng chỉ −0,36 % ở 25k và −1,12 % ở 100k. Audio mẫu 3 s ở encoder cho −5,1 % đến −5,9 %.
- **Lý do: giọng đã có sẵn trong μ.**
  - Lúc train, mẫu nào có mel cho sẵn thì encoder cũng nhận audio mẫu cắt từ chính vùng đó, nên decoder không cần học lấy
    giọng từ mel cho sẵn.
  - CosyVoice [37] cũng ghép mel cho sẵn như H1, nhưng ở đó μ chỉ mang nội dung, nên decoder buộc phải lấy giọng từ mel cho sẵn.
- **Đường audio mẫu của encoder ở H1 kém nhạy với giọng hơn mô hình nền.**
  - Audio mẫu sai người làm loss tăng 16 % ở H1, so với 22,6 % ở mô hình nền. Điều này khớp với mức −0,016 khi không có mel
    cho sẵn.
  - Khả năng cao là do audio mẫu của encoder bị tăng cường (nhiễu, tiếng vang) ở khoảng 1/4 số mẫu train. Chưa tách được khỏi
    batch 16 và ghép câu.
- **Giả thuyết cho việc mel cho sẵn dài lại kém hơn 3 s (−0,008):** lúc sinh, vùng mel cho sẵn của x_t tự trôi theo vận tốc
  mô hình đoán. Vùng này không được học, vì loss bỏ qua nó, nên decoder nhận một đầu vào chưa gặp lúc train.
- **Không phải lỗi mã:** đường mel cho sẵn lúc train và lúc sinh khớp nhau, và phép đo trên không đi qua bước sinh.

Hệ quả: nếu H1b (cross-attention) train cùng công thức thì sẽ gặp đúng hai vấn đề trên. Vì vậy **thay nhánh H1b bằng G1 lần 2**
dưới đây. H1b không làm ở lần này.

**G1 lần 2: "H1 buộc"** (_luật ghi 07/12/2026, trước khi train. Cấu hình `configs/experiment/pho_nen_h1_buoc.yaml`; cổng sớm
`matcha_prep/kiem_dung_tien_to.py`; đo `matcha_prep/zs_h1.py --lan2`; lệnh ở `THUE_MAY.md` mục 16_)

- **Train.** Y hệt G1, để so sánh sạch: cùng điểm khởi tạo 400k, cùng dữ liệu, cùng ba kiểu mẫu, batch 16, lr 1e-4, EMA
  0,9999, 100 000 bước. Chỉ khác hai chỗ:
  1. Mẫu có mel cho sẵn: encoder không nhận audio mẫu và dùng ID rỗng (`model.tien_to.bo_giong_khi_co`). Giọng chỉ còn ở mel
     cho sẵn. Mẫu không có mel cho sẵn (một nửa) giữ nguyên đường audio mẫu của encoder, để chế độ zero-shot không cần lời vẫn
     chạy.
  2. Không tăng cường.
- **Khi sinh có mel cho sẵn.**
  - Encoder không nhận audio mẫu và dùng ID rỗng, như lúc train.
  - Trước mỗi bước Euler, vùng mel cho sẵn của x_t được đặt lại đúng dạng lúc train: (1 − (1 − σ_min)·t)·z + t·mel, với z là
    nhiễu ban đầu (`--thay-dau`).
- **Cổng sớm.** Đo trên CPU ở máy nhà, bằng trọng số thô của checkpoint đầy đủ. Không dùng bản EMA vì ở 20k bước EMA vẫn còn
  khoảng 13,5 % trọng số khởi tạo.
  - Chỉ số: Δ loss trên câu đích khi mel cho sẵn là câu của đúng người, so với câu của một người khác cùng giới. Mỗi câu đi kèm
    lời của nó. Đo trên 40 cặp cùng giới của val_zs (cặp của lần đo G1), 5 mức t, cùng nhiễu.
  - Mức tham chiếu: H1 của G1 đạt −0,36 % (25k) và −1,12 % [−1,44; −0,81] (100k).
  - Mốc 20k:

    | Δ ở 20k | Việc tiếp theo |
    |---|---|
    | ≤ −3,0 % và cận trên < 0 | Train tiếp tới 100k |
    | Trong khoảng (−3,0 %; −1,0 %] | Xem lại một lần ở 30k |
    | > −1,0 % | Dừng, trả máy |

  - Mốc 30k (chỉ khi phải xem lại): train tiếp nếu cận trên < 0 và thỏa một trong hai điều kiện:
    - Δ ≤ −3,0 %;
    - Δ ≤ −2,0 % và |Δ| ≥ 1,3 lần |Δ ở 20k|.

    Ngược lại thì dừng.
  - Mốc 10k chỉ để xem.
  - Lý do chọn ngưỡng:
    - −3,0 % là khoảng một nửa lượng giọng mà audio mẫu 3 s ở encoder mang, và gần gấp ba mức G1 đạt sau 100k bước.
    - −1,0 % là mức G1 đạt được khi không bị buộc.
    - Mốc 30k và điều kiện xu hướng để không dừng nhầm một mô hình học chậm nhưng vẫn đang tiến.
- **Đo và luật cuối.**
  - Đo như G1: cùng 125 câu val_zs, cùng file nguồn audio mẫu, seed, cấu hình sinh và số đo.
  - Cách xét luật: H1 buộc 100k (bản EMA), cả câu nguồn audio mẫu làm mel cho sẵn, có đặt lại vùng đầu.
  - **Đạt** khi so với mô hình nền 400k: Δ SECS cặp ≥ +0,05 với cận dưới > 0, và Δ CER ≤ +1,0 điểm.
- **Đo phụ, không xét luật:**
  - đường học ở 25k, 50k, 75k;
  - cả câu nhưng vùng đầu tự trôi (tách phần lợi của việc đặt lại vùng đầu);
  - 3 s làm mel cho sẵn;
  - không có mel cho sẵn (chế độ không cần lời);
  - web hiện tại;
  - audio thu ở nhà.
- **Sau G1 lần 2:**
  - Đạt: H1 buộc vào mô hình nền mới (bước 3a), cùng với dữ liệu H2.
  - Tăng nhưng dưới +0,05: giữ H1 buộc nếu rào G4 cho phép; H2 thành hướng chính.
  - Không tăng (cận trên ≤ 0), hoặc dừng ở cổng sớm: với 710 người nói, decoder không học được cách lấy giọng từ audio mẫu,
    kể cả khi bị buộc. Bỏ H1 và H1b ở quy mô này; H2 thành hướng chính.
- Phần chuẩn bị H2 (danh sách nguồn, kiểm giấy phép) làm song song, không chờ G1 lần 2.

**Lộ trình sau rà soát khả năng thành công** (_07/12/2026, nhóm đồng ý. Train từ đầu được phép, nếu có lý do._)

- **Vì sao phải rà soát.** Đích ≥ 80 % giống là do ta tự đặt, chưa có mốc so bên ngoài.
  - Bài báo PhoAudiobook [3] cho VALL-E, VoiceCraft và XTTS-v2 train trên cùng dữ liệu. Độ giống giọng do người nghe chấm
    trên người nói chưa gặp chỉ đạt 3,32–3,56 (audio thật 3,90).
  - viXTTS, học thêm 1 017 giờ viVoice, còn 2,63.
  - Như vậy, với dữ liệu này, kiến trúc to hơn không phải chìa khóa, và dữ liệu khác miền không tự động giúp.
  - Jia và cs. [24]: bộ mã hóa người nói học trên 18 nghìn người, trong khi bộ tạo giọng chỉ học 1,2 nghìn người, vẫn giúp
    độ giống với người chưa gặp. Zero-shot cần hàng nghìn người nói.
- **Bước 1. Mốc tham chiếu** (không thuê máy, luật ngay dưới đây). Điểm dừng A: mốc dưới 75 % thì hạ đích zero-shot.
- **Bước 2. Một lần thuê, dựng dữ liệu một lần, chạy lần lượt ba thử nghiệm ngắn từ 400k, mỗi cái có cổng sớm:**
  - H1 buộc (G1 lần 2 ở trên);
  - vector người nói lấy từ một mô hình nhận dạng người nói khác ECAPA (phần tùy chọn của H3), để không học theo thước đo;
  - audio mẫu dài 3–10 s cho encoder.

  Điểm dừng B: không cái nào tăng ít nhất +0,02 thì các cách chỉnh kiến trúc đã hết, với 710 người nói.
- **Bước 3. H2 thử nhỏ trước** (vài trăm người mới, train ngắn, xem SECS có tăng theo số người không), rồi mới làm lớn.
  Train từ đầu một mô hình lớn hơn chỉ ở bước này. Điểm dừng C: bản thử nhỏ không tăng thì dừng H2.
- G1 lần 2 không thuê máy riêng mà chạy trong lần thuê của bước 2.

**Mốc tham chiếu** (_luật ghi 07/12/2026, trước khi đo. Script `matcha_prep/zs_tham_chieu.py`, đo trên Colab bằng
`dong_goi_colab_zs.py --trinh zs_tham_chieu.py`_)

- **Mô hình.** F5-TTS tiếng Việt của hynt [44], giấy phép CC-BY-NC-SA-4.0.
  - Hai checkpoint: bản 1 000 giờ (viVoice, VLSP 2021–2023) và bản 6 000 giờ (thẻ mô hình không mô tả dữ liệu).
  - Dùng mã của tác giả, ghim commit `e74db9d`.
  - **Chỉ để đo mốc, không đưa vào sản phẩm.**
- **Câu và audio mẫu.** 125 câu val_zs, cùng câu nguồn audio mẫu như G1. Audio mẫu cắt theo ranh giới từ (MAS của mô hình
  nền), kèm đúng lời của đoạn cắt:
  - **≤ 10 s:** đoạn dài nhất có hai đầu là dấu câu hoặc đầu/cuối câu, ưu tiên không bắt đầu ở đầu câu. Điểm cắt dời tới
    khung nhỏ tiếng nhất trong ±70 ms.
  - **3 s:** các từ nằm trọn trong cửa sổ 3 s mà encoder của mô hình nền nhận (cùng lượng thông tin).
- **Sinh.** Cả câu trong một lượt. NFE 32, CFG 2, sway −1, tốc độ 1 (mặc định của F5). Seed theo câu.
- **Đo.**
  - Như G1: SECS cặp ECAPA, % giống, CER PhoWhisper-medium.
  - Thêm SECS cặp và % giống bằng WavLM-SV làm thước thứ hai.
  - Mô hình nền 400k và web được đo lại trong cùng lần chạy, dùng file đã sinh ở G1.
- **Luật.** Mốc là % giống ECAPA của checkpoint tốt hơn, với audio mẫu ≤ 10 s.

  | Mốc | Việc tiếp theo |
  |---|---|
  | Dưới 75 % | Hạ đích zero-shot, ghi mức đã đạt; dừng chi tiền thuê máy cho zero-shot |
  | Từ 75 % đến dưới 80 % | Chỉ làm phần rẻ của bước 2: H1 buộc và vector người nói; chưa làm H2 |
  | Từ 80 % trở lên | Làm bước 2 đầy đủ; H2 tùy kết quả bước 2 |

  Nếu ECAPA và WavLM-SV cho Δ so với nền ngược chiều nhau, và cả hai đều ngoài khoảng tin cậy, thì không quyết bằng số mà
  phải nghe trước.
- **Lưu ý khi đọc kết quả.** F5 học trên dữ liệu khác miền (YouTube, VLSP) và được tinh chỉnh từ một bản đã học trên khối
  dữ liệu rất lớn. Vì vậy mốc chỉ cho biết mức giống đạt được trên thước đo của ta, không phải mức ta tự train được với
  dữ liệu hiện có.

**Kết quả mốc tham chiếu (đo 08/12/2026 trên Colab T4): mốc 98 %, thuộc nhánh "làm bước 2 đầy đủ".** Số đo ở
`do_zs_tham_chieu/bao_cao_tham_chieu.md`.

| Cách sinh (125 câu val_zs) | SECS ECAPA | % giống ECAPA | % giống WavLM | CER % |
|---|---|---|---|---|
| Mô hình nền 400k, audio mẫu 3 s | 0,699 | 68 | 84 | 1,7 |
| Web hiện tại (ct_abc), audio mẫu 3 s | 0,678 | 63 | 76 | 1,5 |
| F5 1 000 giờ, audio mẫu ≤ 10 s (mốc) | 0,830 | 98 | 103 | 1,1 |
| F5 6 000 giờ, audio mẫu ≤ 10 s | 0,819 | 97 | 100 | 1,5 |
| F5 1 000 giờ, audio mẫu 3 s | 0,780 | 88 | 97 | 0,6 |
| F5 6 000 giờ, audio mẫu 3 s | 0,777 | 88 | 93 | 0,4 |

- **Hai thước đo cùng chiều.** So với mô hình nền, mốc tăng +0,130 ± 0,012 SECS theo ECAPA và +0,023 ± 0,003 theo WavLM-SV.
  F5 hơn mô hình nền ở 98 % số câu và ở cả 5 người, kể cả giọng nam Mai_Phương (0,704 lên 0,810).
- **Với cùng 3 s audio mẫu, F5 đạt 88 %, còn mô hình nền 68 %.** Vậy chỗ nghẽn nằm ở mô hình của ta (cách đưa giọng và quy
  mô học), không ở độ dài audio mẫu hay ở thước đo.
- **Audio mẫu dài giúp rõ cho kiểu mô hình nghe thẳng audio mẫu:** 88 % lên 98 %. Điều này củng cố hướng H1, với điều kiện
  decoder học được cách lấy giọng.
- **Hai điểm cần lưu ý khi đọc kết quả:**
  - Câu F5 sinh ra giống audio mẫu hơn cả câu thật giống audio mẫu (0,862 so với 0,830), tức F5 chép mạnh cả điều kiện thu
    âm. Hai hệ đều dùng audio mẫu cùng bản thu, nên phép so vẫn công bằng.
  - Chưa loại trừ được khả năng một số người đọc của val_zs có trong dữ liệu train của F5 (kênh sách nói trên YouTube). Dấu
    hiệu cho thấy F5 không nhớ sẵn giọng: audio mẫu 3 s kém rõ so với ≤ 10 s, và viXTTS (học trên viVoice) không có lợi thế
    trên PAB-U [3]. Muốn chắc thì đo thêm trên audio thu ở nhà.

**Vì sao F5 tiếng Việt zero-shot tốt (tra cứu 11/12/2026).** Nguồn: thẻ mô hình `hynt/F5-TTS-Vietnamese-ViVoice`; README và
`fine_tuning.sh` của `nguyenthienhy/F5-TTS-Vietnamese`; bài F5-TTS (arXiv 2410.06885); thư mục `F5TTS_Base` của
`SWivid/F5-TTS`.

- **Không phải học từ 1 000 giờ: đây là bản tinh chỉnh của F5-TTS Base.**
  - Thẻ mô hình ghi đây là bản tinh chỉnh của F5-TTS, mô hình gốc là F5-TTS_Base. `fine_tuning.sh` chạy
    `--finetune --pretrain .../pretrained_model_1200000.pt`, đúng tên checkpoint `F5TTS_Base/model_1200000` của SWivid.
  - Bảng từ vựng của họ (`config.json`, 2 566 token) chứa 2 544/2 545 token của F5 gốc, kể cả 1 295 âm tiết pinyin tiếng Trung.
    Phần thêm chỉ là 22 chữ Việt có dấu.
  - F5 Base có 335,8M tham số (DiT 22 lớp, 1 024 chiều). Nó được train trên khoảng 95 000 giờ tiếng Anh và tiếng Trung
    (Emilia), 1,2 triệu bước, mỗi bước 307 200 khung (0,91 giờ audio), hơn một tuần trên 8 GPU A100 80 GB.
  - Phần tiếng Việt khoảng 1 000 giờ, gồm viVoice và VLSP 2021–2023. Dữ liệu được tách nhạc bằng Demucs, cắt đoạn 1–30 s và
    lọc lời bằng ASR. Tinh chỉnh mất 1,5 tháng trên một RTX 3090, batch 3 200 khung. Bản 6 000 giờ ra sau.
- **Lượng dữ liệu tiếng Việt không quyết định độ giống.**
  - Bản 6 000 giờ không giống hơn bản 1 000 giờ (97 % so với 98 %; với audio mẫu 3 s cả hai đều 88 %).
  - Trong bài F5, bản nhỏ (158M) cùng kiến trúc train từ đầu trên 945 giờ tiếng Trung, 800K bước, chỉ đạt SIM 0,54 trên
    Seed-TTS test-zh. Bản base 95K giờ đạt 0,69 với cùng cách sinh (không sway), 0,75–0,76 khi có sway.
  - viVoice cũng là dữ liệu của V (bước 3), nhưng không làm mô hình của ta tăng gì.
- **Kiến trúc nghe thẳng audio mẫu.** Mel của audio mẫu nằm ngay trong chuỗi cần sinh, lời của nó được ghép trước lời cần đọc,
  và mọi lớp DiT nhìn thẳng các khung của audio mẫu: mô hình "nói tiếp" giọng mẫu. Ở mô hình của ta, audio mẫu chỉ đi qua
  encoder chữ để thành μ; decoder không thấy audio mẫu.
- **Chi tiết phụ:** vocoder Vocos dùng đúng cấu hình mel (24 kHz, 100 dải); sinh 32 bước, CFG 2, sway −1, trọng số EMA.
- **Có thể có rò rỉ trong mốc 98 %.** viVoice chứa giọng giống người đo: kiểm trùng ở bước 3 thấy William_Whitehead khớp 3 064
  câu (kênh @betterversionvn bị bỏ cả kênh), Nhật_Ngữ_Minh_Việt 106, Sài_Gòn_Voice 77, Mai_Phương 35. F5 tiếng Việt học cả
  viVoice nên có thể đã nghe một số giọng val_zs. Người không có câu khớp nào (50_Nghệ_Sĩ-45-Thanh Hang) vẫn được F5 94 %, so
  với 48 % của mô hình nền. Vậy khả năng zero-shot của F5 là thật; chỉ con số trên val_zs có thể hơi cao.
- **Ý nghĩa.** Thành công này đến từ việc kế thừa một mô hình nền rất lớn (95K giờ, 336M tham số) có kiến trúc nghe thẳng audio
  mẫu. Matcha chỉ có checkpoint công bố cho LJSpeech (1 giọng) và VCTK (108 giọng), nên không có đường kế thừa tương tự. Thêm
  dữ liệu tiếng Việt không thay được phần này.

**Bước 2: ba thử nghiệm ngắn** (_luật ghi 08/12/2026, trước khi train. Cấu hình `pho_nen_h1_buoc`, `pho_nen_sv`,
`pho_nen_am_dai`; đo bằng `matcha_prep/zs_buoc2.py`; lệnh ở `THUE_MAY.md` mục 17. Mã đã kiểm CPU, xem 3.8.5._)

- **Phần chung cho cả ba.**
  - Khởi tạo chỉ trọng số của mô hình nền 400k (optimizer mới, lr 1e-4 cố định). Mỗi thử nghiệm train 20 000 bước. Ba thử
    nghiệm chạy lần lượt trên cùng một máy thuê, dựng dữ liệu một lần.
  - Đo bằng **trọng số thô** của checkpoint mốc 20k. Mô hình nền cũng là trọng số thô. Không dùng EMA 0,9999 vì ở 20k bước
    nó vẫn còn khoảng 13,5 % trọng số khởi tạo.
  - 125 câu val_zs, cùng câu nguồn audio mẫu, seed và cấu hình sinh như G1. Số đo như mốc tham chiếu: SECS cặp và % giống
    bằng ECAPA, WavLM-SV làm thước thứ hai, CER.
- **A. H1 buộc** (G1 lần 2 ở trên, batch 16).
  - Cách xét luật: cả câu nguồn audio mẫu làm mel cho sẵn, có đặt lại vùng đầu.
  - Đo phụ: không có mel cho sẵn.
  - Cổng sớm bằng loss (`kiem_dung_tien_to.py`) ở 10k và 20k chỉ để xem, không dùng để quyết.
- **B. Vector người nói** (`pho_nen_sv`, công thức của mô hình nền, batch 32).
  - Vector: x-vector của `speechbrain/spkrec-xvect-voxceleb` (VoxCeleb 1+2, khoảng 7 000 người; kiến trúc khác ECAPA dùng để
    đo), trừ vector trung bình của tập train.
  - Khi train, mỗi mẫu dùng vector của **một câu khác** cùng người. Vector đi qua lớp chiếu khởi tạo 0 rồi cộng vào embedding
    ID; bỏ ngẫu nhiên 20 %. Cơ sở: [24], [27].
  - Cách xét luật: audio mẫu 3 s cộng x-vector của cả câu nguồn audio mẫu.
  - Đo phụ: không có x-vector.
- **C. Audio mẫu dài cho encoder** (`pho_nen_am_dai`, công thức của mô hình nền, batch 32).
  - Ghi 09/12/2026, trước khi C có số đo: batch 32 hết bộ nhớ RTX 3090 24 GB. Nên C chạy batch 16 × cộng dồn gradient 2 lần,
    vẫn 32 câu mỗi bước optimizer, cùng tốc độ học, cùng 20 000 bước. Tới mốc đo, C đã học số câu như A và B. Mô hình không có
    BatchNorm, nên cộng dồn gần như tương đương một batch 32. Luật giữ nguyên.
  - Một nửa số mẫu train có audio mẫu dài ngẫu nhiên 3–10 s, cắt trong một câu khác cùng người, không che loss. Nửa còn lại
    giữ đoạn 3 s trong chính câu như mô hình nền.
  - Cách xét luật: audio mẫu tối đa 10 s (cả câu nguồn nếu ngắn hơn).
  - Đo phụ: audio mẫu 3 s.
- **Luật cho từng thử nghiệm**, so với mô hình nền 400k theo cặp câu:
  - **Đạt** khi Δ SECS ECAPA ≥ +0,02 với cận dưới > 0, và Δ CER ≤ +1,0 điểm.
  - Nếu WavLM-SV cho Δ ngược chiều và cả hai đều ngoài khoảng tin cậy thì phải nghe trước khi quyết.
  - Lý do chọn +0,02: lớn hơn rõ mức tăng tự nhiên khi train thêm 20k bước (100k bước chỉ cho khoảng +0,016, Z1-3c), và
    bằng mức tốt nhất của mọi cách đã thử (Z2).
- **Sau bước 2:**
  - Có thử nghiệm đạt: train tiếp thử nghiệm có Δ SECS lớn nhất tới 100k trên cùng máy thuê (chạy tiếp từ `last.ckpt` của
    nó), rồi đo bản EMA 100k bằng **luật cuối**: Δ SECS ECAPA ≥ +0,05 với cận dưới > 0, và Δ CER ≤ +1,0. H1 buộc thì đo bằng
    `zs_h1.py --lan2` (luật G1 lần 2, cùng ngưỡng); B hoặc C thì đo bằng `zs_buoc2.py --moc 099999_ema --luat cuoi`.
  - Đạt luật cuối: thử nghiệm đó thành hướng của mô hình nền mới, gộp với các thử nghiệm đạt khác và với H2 ở lần train sau.
  - Không thử nghiệm nào đạt luật bước 2: điểm dừng B, sang bước 3 (H2 thử nhỏ).

**Kết quả bước 2 (đo 09/12/2026 trên Colab T4): không thử nghiệm nào đạt, nên dừng ở điểm dừng B và sang bước 3 (H2 thử
nhỏ).** Số đo ở `do_zs_buoc2/bao_cao_buoc2.md`. Đo bằng trọng số thô ở mốc 20k, so với mô hình nền 400k trên 125 câu val_zs.
Thử nghiệm C chạy batch 16 × cộng dồn 2 (đã ghi ở trên).

| Cách sinh | SECS ECAPA | % giống ECAPA | Δ SECS ECAPA so với nền | Δ SECS WavLM | CER % |
|---|---|---|---|---|---|
| Mô hình nền 400k, audio mẫu 3 s | 0,699 | 68 | — | — | 1,7 |
| A. H1 buộc, cả câu nguồn làm mel cho sẵn (xét luật) | 0,568 | 43 | −0,131 ± 0,012 | −0,026 ± 0,006 | 1,9 |
| A. H1 buộc, không mel cho sẵn | 0,650 | 58 | −0,049 ± 0,007 | −0,009 ± 0,003 | 2,1 |
| B. Vector người nói, có x-vector (xét luật) | 0,684 | 63 | −0,016 ± 0,005 | −0,004 ± 0,002 | 1,4 |
| B. Vector người nói, không x-vector | 0,684 | 64 | −0,016 ± 0,005 | −0,005 ± 0,002 | 1,5 |
| C. Audio mẫu dài, audio mẫu 10 s (xét luật) | 0,670 | 60 | −0,030 ± 0,009 | −0,007 ± 0,003 | 1,3 |
| C. Audio mẫu dài, audio mẫu 3 s | 0,681 | 63 | −0,019 ± 0,005 | −0,006 ± 0,002 | 1,3 |

- **Hai thước đo cùng chiều ở cả ba thử nghiệm:** ECAPA và WavLM-SV đều cho Δ âm. Δ CER của cả ba nằm trong giới hạn: A
  +0,3, B −0,2, C −0,4.
- **So trong cùng một mô hình, phần mới thêm không giúp.** Bảng dưới tính lại từ số đo từng file của Colab
  (`dac_trung_colab.jsonl`), khớp báo cáo: nền 0,6995. Khoảng tin cậy 95 % theo câu.

  | Thử nghiệm | Phần mới thêm | Hiệu SECS ECAPA | Câu tốt hơn |
  |---|---|---|---|
  | A | Thêm mel cho sẵn (so với không có) | −0,082 ± 0,011 | 10 % |
  | B | Thêm x-vector (so với không có) | +0,000 ± 0,003 | 50 % |
  | C | Audio mẫu 10 s (so với 3 s) | −0,011 ± 0,007 | 42 % |

  - Lớp chiếu x-vector của B có học: phần cộng vào embedding ID bằng khoảng 17 % độ lớn embedding ID. Dù vậy, khi đã có
    audio mẫu 3 s thì nó không đổi giọng sinh ra.
  - Với C, audio mẫu dài làm giọng kém giống hơn audio mẫu 3 s, dù một nửa số mẫu train đã dùng audio mẫu 3–10 s.
- **Cách sinh y hệt mô hình nền cũng thấp hơn nền.** B không x-vector thấp hơn nền −0,016 ± 0,005; C audio mẫu 3 s thấp hơn
  −0,019 ± 0,005. Có thể do train tiếp 20k bước từ 400k với optimizer mới rồi đo bằng trọng số thô; chưa tách được nguyên
  nhân. Kết luận không đổi: so trong cùng mô hình, không thử nghiệm nào cho thấy phần mới thêm có ích.
- **A thất bại rõ nhất:** khi encoder không nhận giọng, decoder lấy được rất ít giọng từ mel cho sẵn (43 %, gần như mất
  giọng). Lần train này cũng làm yếu đường audio mẫu của encoder (−0,049). Điều này khớp với lần kiểm CPU sau G1: decoder bỏ
  qua giọng trong mel cho sẵn. Cả hai lần thử H1 (G1 và H1 buộc) đều không đạt.

**Bước 3: H2 thử nhỏ bằng viVoice** (_thiết kế 09/12/2026, nhóm đồng ý dùng viVoice. Luật chốt 09/12/2026, trước khi train._)

- **Câu hỏi.** Thêm giọng mới vào dữ liệu train thì độ giống zero-shot với người chưa gặp có tăng rõ không?
- **Cơ sở.**
  - P-Flow cùng kiểu đưa audio mẫu như mô hình nền: 2 456 người nói, đạt SECS 0,544 so với trần 0,64.
  - VALL-E 2: độ giống tăng khi dữ liệu nhiều giọng hơn.
  - Mô hình nền học 710 người và đã gần bão hòa (Z1-3c).
- **Dữ liệu thêm: viVoice** (186 kênh YouTube, 887 772 câu, khoảng 1 017 giờ, 24 kHz).
  - Đã có lời, đã khử nhiễu và nhạc; CC-BY-NC-SA-4.0, chỉ cho nghiên cứu.
  - Mỗi kênh là một giọng, như bộ dữ liệu chia.
  - Không chạy lại ASR hay cắt đoạn. Chỉ đưa về định dạng của dữ liệu train (`matcha_prep/build_vivoice.py`, cùng các hàm của
    `build_pho_nen.py`):
    - 22 050 Hz, mono, 16-bit;
    - −20 LUFS theo kênh;
    - IPA và các bộ lọc rẻ như PhoAudiobook;
    - mỗi kênh một ID trong 810–1022.
  - Câu dài 5–15 s: nhánh audio mẫu cần câu ≥ 4 s, trong khi viVoice trung bình chỉ khoảng 4,1 s.
- **Khảo sát 3 trong 354 file** (09/12/2026, `data/vivoice_khao_sat/khao_sat.txt`): 7 524 câu, 8,65 giờ, 182 kênh.
  - **Âm thanh:** WAV 16-bit, 24 kHz, mono. Độ dài trung vị 3,4 s.
  - **Cửa sổ 5–15 s** giữ 30 % số câu nhưng 55 % số giờ, khoảng 559 giờ cả bộ (89 GB wav 22 050 Hz). Đã chốt cửa sổ này.
    Cửa sổ 4–15 s được khoảng 691 giờ, nhưng phần tính loss sau đoạn audio mẫu 3 s chỉ còn 1–2 s.
  - **Văn bản** có chữ hoa và dấu câu; 13 % câu có chữ số. Thử trên 120 câu: 94 % qua bộ lọc (6 % có hơn 2 từ nước ngoài);
    không gặp ký hiệu IPA ngoài bảng. Tốc độ đọc trung vị 4,2 âm tiết/s.
  - **Hai kênh lớn nhất là nền tảng sách nói, podcast nhiều người đọc:** @FonosVietnam và @VoizFM, khoảng 21 % số giờ. Vậy
    "mỗi kênh một giọng" không đúng với hai kênh này: một ID ứng với nhiều người, và số giọng thật nhiều hơn 186. Với mục
    đích zero-shot thì không hại, vì lúc train ID bị bỏ ngẫu nhiên và audio mẫu lấy từ chính câu. Nhưng chống rò rỉ phải
    kiểm cả theo từng câu.
- **Chống rò rỉ** (`matcha_prep/kiem_trung_vivoice.py`, ECAPA), dựa trên từng câu:
  - **mức câu:** câu viVoice giống tâm một người đo từ ngưỡng câu trở lên thì bỏ câu đó.
    - Ngưỡng câu = min(p5 cùng người, p99,9 khác người), tính trên 25 người đo, bằng 0,701.
    - "Cùng người" là câu thật so với tâm các câu còn lại của chính người đó; p5 = 0,815.
    - "Khác người" là câu thật so với tâm người đo khác; p99,9 = 0,701.
    - Lấy min để bắt gần hết câu của một người đo, đổi lại bỏ nhầm một phần nhỏ câu.
  - **mức kênh:** kênh có từ 10 % số câu bị bỏ ở mức câu trở lên thì bỏ cả kênh. Một kênh một người đọc, cùng người với
    một người đo nhưng thu ở chỗ khác, có thể chỉ một phần câu vượt ngưỡng; bỏ cả kênh để phần còn lại không lọt vào train.
  - **Không dùng tâm cả kênh để quyết.** Tâm của kênh nhiều người đọc gần như là "giọng trung bình", nên giống mọi người đo
    (trung vị 0,61). Chạy thử trên 3 file thật, ngưỡng 0,70 theo tâm kênh bỏ nhầm 14/165 kênh, trong đó có cả Fonos và Voiz.
  - **Chạy thử trên 3 file thật** (2 084 câu, 165 kênh; 09/12/2026):
    - mức câu bỏ 55 câu (2,6 %) ở 17 kênh;
    - mức kênh 10 % bỏ thêm 9 kênh, tổng bỏ 171 câu (8,2 %); Fonos và Voiz được giữ, chỉ mất vài câu.
    - Câu bị bắt nhiều nhất giống William_Whitehead (24 câu), dồn ở @betterversionvn (11/58 câu, 19 %; kênh này bị bỏ cả kênh).
    - Mức 20 % ban đầu suýt để lọt kênh này, nên hạ xuống 10 %.

    Thận trọng theo chiều này làm V khó đạt hơn, không dễ hơn.
- **Một lần train: V** (`pho_nen_h2_vv`, PhoAudiobook + viVoice):
  - khởi tạo trọng số mô hình nền 400k;
  - EMA 0,9999, batch 32, lr 1e-4;
  - 50 000 bước.
- **Không train K** (_sửa 09/12/2026, trước khi train_). Thiết kế đầu có thêm lần đối chứng K, cùng công thức nhưng chỉ
  PhoAudiobook (`pho_nen_h2_dc`, config giữ lại). Bỏ K đỡ khoảng 8–9 giờ thuê. Cái giá: hiệu V − nền 400k gộp ba phần, không
  tách được:
  - phần của giọng mới, là điều cần đo;
  - hiệu ứng train tiếp với optimizer mới: ở bước 2 khoảng −0,017, làm V khó đạt hơn;
  - EMA: mô hình nền không có EMA. Phần này có thể làm V dễ đạt hơn, nên luật thêm điều kiện chặn bằng trọng số thô của V.
- **Tập đo: 25 người chưa gặp**, gồm val_zs (5 người) và PAB-U (20 người, `test_pabu.tsv`).
  - Cùng miền sách nói với PhoAudiobook, nên V không được lợi nhờ trùng miền với viVoice.
  - val_zs vẫn báo riêng để so với các số cũ.
- **Luật** (sửa 09/12/2026, trước khi train; đo bằng `matcha_prep/zs_h2.py`). So V mốc 50k, bản EMA, với mô hình nền 400k,
  theo cặp câu, trên 25 người:

  | Kết quả | Kết luận |
  |---|---|
  | Δ SECS ECAPA ≥ +0,02 với cận dưới > 0, Δ CER ≤ +1,0, WavLM-SV cùng chiều, và bản thô V 50k cũng tăng với cận dưới > 0 | Đạt: H2 đúng hướng, mở rộng dữ liệu |
  | Như trên nhưng bản thô không tăng chắc chắn | Nhóm quyết: phần tăng có thể chỉ do EMA |
  | Tăng với cận dưới > 0 nhưng dưới +0,02 | Nhóm quyết: dừng, hoặc train K rồi xét bằng luật ban đầu |
  | Ngoài các trường hợp trên | Điểm dừng C: dừng H2 |

  - Bản EMA ở mốc 25k chỉ để xem.
  - ECAPA và WavLM-SV ngược chiều, cả hai ngoài khoảng tin cậy, thì nghe trước khi quyết.
  - Luật ban đầu (chốt 09/12/2026, trước khi sửa): so V với K cùng mốc 50k, bản EMA. Đạt khi Δ SECS ECAPA ≥ +0,02 với cận
    dưới > 0, Δ CER ≤ +1,0, WavLM-SV cùng chiều.
- **Lưu ý khi đọc kết quả.** viVoice chỉ thêm 186 giọng, tức tăng khoảng 26 % số người. Nếu không đạt, kết luận chỉ là
  "thêm vài trăm giọng chưa đủ". Không suy ra được rằng hàng nghìn giọng cũng không giúp.

**Kết quả bước 3 (đo 10/12/2026 trên Colab T4): không đạt, điểm dừng C, dừng H2.** Số đo ở `do_zs_h2/bao_cao_h2.md`. 246 câu
của 25 người chưa gặp; khoảng tin cậy 95 % theo câu.

- **Dữ liệu và train** (máy thuê 09–10/12/2026; báo cáo dữ liệu ở `runs/h2_may_thue/`):
  - viVoice dựng được 245 976 câu, 512,5 giờ, 186 kênh.
  - Kiểm trùng bỏ 20 944 câu (8,51 %): mức câu 6 582 câu (2,68 %) ở 100 kênh, mức kênh thêm 10 kênh. Fonos và Voiz được giữ
    (bỏ 3,9 % và 6,7 % số câu).
  - Còn 225 032 câu viVoice, 468,1 giờ. `train_h2.txt` có 500 836 câu, md5 `0bf33b565f2a88207157d6777d3a4ac0`. Phần
    PhoAudiobook 275 804 câu, 879,0 giờ, đúng như lúc train mô hình nền. So với mô hình nền: số giờ tăng 53 %, số giọng tăng
    khoảng 25 %.
  - Train 50k bước trong 9 giờ 22 phút (1,48 it/s). Một batch ở epoch đầu bị tràn số fp16; GradScaler bỏ qua bước đó. Loss
    val (val PhoAudiobook) ở 50k là 1,556, ngang mô hình nền 400k (1,543).

| Cách sinh | SECS ECAPA | % giống ECAPA | Δ SECS ECAPA so với nền | CER % |
|---|---|---|---|---|
| Mô hình nền 400k | 0,628 | 55 | — | 1,9 |
| V, EMA 50k (xét luật) | 0,629 | 56 | +0,001 ± 0,004 | 1,6 |
| V, EMA 25k (chỉ để xem) | 0,629 | 56 | +0,001 ± 0,004 | 1,6 |
| V, trọng số thô 50k (chặn) | 0,614 | 52 | −0,014 ± 0,005 | 1,7 |

- **Không đạt rõ ràng.** Cận trên của Δ là +0,005, xa ngưỡng +0,02. WavLM-SV −0,001 ± 0,002. Điều kiện chặn cũng không qua.
  CER giảm nhẹ (−0,3 ± 0,2 điểm).
- **Bỏ K không đổi kết luận.** Ước K bản EMA = nền + hiệu ứng train tiếp (−0,014 đến −0,019, theo bản thô của V và bước 2) +
  phần EMA (+0,015, đo dưới đây). Khi đó V − K chỉ khoảng 0 đến +0,005. Muốn V − K đạt +0,02 thì hiệu ứng train tiếp phải từ
  −0,034 trở xuống, gấp đôi mọi lần đã thấy.
- **Theo người** (mỗi người một phiếu): +0,008 ± 0,010, tăng ở 16/25 người; vẫn dưới +0,02. Theo tập: val_zs −0,010 ± 0,005,
  PAB-U +0,013 ± 0,006. Chia theo tập chỉ để xem, không xét luật. Khoảng tin cậy theo câu hẹp hơn thực, vì các câu của cùng
  một người không độc lập.
- **25k và 50k như nhau** (+0,000 ± 0,003): train thêm trên dữ liệu này không có xu hướng tăng.
- **Phát hiện phụ: EMA.** Cùng mốc 50k, bản EMA hơn trọng số thô +0,015 ± 0,004 (ECAPA) và +0,004 ± 0,002 (WavLM-SV). Mô hình
  nền và `ct_abc` đều train không có EMA.
- Cột "% giống WavLM" của báo cáo dao động rất lớn (±33), vì với WavLM-SV mức "cùng người" và "khác người" rất sát nhau.
  Luật không dùng cột này.
- **Sau bước 1–3.** H1 (hai lần), vector người nói, audio mẫu dài, thêm 186 giọng viVoice, và các chỉnh lúc sinh của Z2 đều
  không tăng được +0,02. Như lưu ý ở trên, kết luận về H2 chỉ là "thêm vài trăm giọng chưa đủ".

**Vòng chẩn đoán sau bước 3** (_luật ghi 11/12/2026, trước khi sinh và đo. Driver `matcha_prep/zs_chan_doan.py`; đo trên
Colab bằng `dong_goi_colab_zs.py --trinh zs_chan_doan.py`. Không thuê máy._)

- **Vì sao.** Phân tích lại các vector ECAPA đã đo (11/12/2026, CPU) tách sai lệch giọng của zero-shot thành hai phần:
  - **Dấu vết giọng máy**: phần lệch chung cho mọi câu sinh, bất kể ai nói. Chiếm 22–30 % sai lệch ở mô hình nền và web; F5
    chỉ 13 %. Ở 5 giọng đích với HiFi-GAN universal là 48 %, và vocoder GTA ft050k hạ xuống 17 %.
  - **Nét riêng giữ được**: mô hình nền giữ 56 % nét riêng của 25 người chưa gặp; F5 với audio mẫu 3 s giữ 83 %. Không thử
    nghiệm nào trước đây làm số này tăng (V của bước 3 vẫn 56 %).
  - Tài liệu: P-Flow, cùng kiểu đưa audio mẫu với mô hình nền, sinh từ nhiễu chuẩn (T = 1) và dùng guidance theo μ trung
    bình (SECS 0,492 → 0,544, WER 3,7 → 2,6). Zero-shot của ta sinh với T 0,3 và chưa từng đo kiểu guidance này.
- **Ba câu hỏi.**
  1. Chỉ đổi cách sinh của web thì zero-shot có giống hơn không?
  2. Dấu vết giọng máy còn lại có đủ lớn không, và ước trên người đã gặp thì có dùng được cho người chưa gặp không? Đây là
     điều kiện để một vocoder học lại trên mel zero-shot có ích.
  3. Nét riêng bị thiếu là do mô hình chưa khái quát sang người lạ (đòn bẩy: thêm giọng), hay do vẽ giọng kém cả với người đã
     gặp (đòn bẩy: cỡ mô hình)?
- **Câu đo.**
  - Người chưa gặp: 246 câu của 25 người như bước 3 (val_zs và PAB-U). Audio mẫu 3 s cắt trong một câu khác của cùng người.
  - Người đã gặp: 200 câu val của `build_pho_nen.py`, của 200 người có trong train, nhưng các câu này không có trong train.
    Mỗi người lấy 6 câu `train_thu`, chọn bằng seed cố định. Audio mẫu 3 s cắt trong một trong 6 câu đó; tâm giọng thật là
    trung bình của 6 câu đó.
- **Cách sinh.** Mọi cách: K1, seed theo câu, 10 bước, HiFi-GAN universal.

  | Nhãn | Câu đo | Cách sinh | Vai |
  |---|---|---|---|
  | web | chưa gặp | ct_abc 19 999, ID rỗng, T 0,3, khử rè 0,02 (web hiện tại) | mốc của câu 1 |
  | kr | chưa gặp | như web, khử rè 0,00025 | câu 1 |
  | mutb | chưa gặp | như web, CFG w = 2 kiểu mu_tb (P-Flow, γ = 1) | câu 1 |
  | mutb_t067 | chưa gặp | như mutb, T 0,667 | câu 1 |
  | mutb_t1 | chưa gặp | như mutb, T 1,0 | câu 1 |
  | tb3 | chưa gặp | trung bình trọng số ct_abc 9 999 / 14 999 / 19 999 (`tools_vi/trung_binh_ckpt.py`), cách sinh như web | câu 1 |
  | nen400 | chưa gặp | mô hình nền 400k, cách sinh như web (lặp lại bước 3) | câu 3 |
  | chep_kr002, chep | chưa gặp | mel thật qua HiFi-GAN universal, khử rè 0,02 / 0,00025 | tham chiếu của vocoder |
  | nen400_zs | đã gặp | mô hình nền 400k, zero-shot | câu 3 |
  | nen400_id, nen400_idam | đã gặp | mô hình nền 400k, chỉ ID / ID cộng audio mẫu | đo phụ |
  | web_zs | đã gặp | ct_abc như web, zero-shot | câu 2 |

- **Số đo.**
  - Như bước 3: SECS cặp ECAPA, % giống, SECS cặp WavLM-SV, CER PhoWhisper-medium. CER chỉ đo cho các cách của câu 1.
  - Phân rã trên vector ECAPA đã chuẩn hóa. Mỗi người một phiếu; khoảng tin cậy 95 % bằng bootstrap theo người, 2 000 lần.
    - Tâm giọng c: trung bình các bản thật khác của cùng người (người đã gặp: 6 câu `train_thu`), đã chuẩn hóa. Giọng trung
      bình m: trung bình tâm giọng của mọi người trong lần đo.
    - Nét riêng giữ được = TB α(câu sinh) / TB α(câu thật), với α(v) = ⟨v − m, c − m⟩ / |c − m|².
    - Dấu vết r = TB(v − c). Phần dấu vết = |r|² / TB |v − c|².
    - Mức tăng nếu bỏ dấu vết, ước chéo theo người = TB cos(v − r, c) − TB cos(v, c), trong đó r bỏ khỏi câu của mỗi người
      được ước trên những người còn lại. Bản ước trên chính các câu đó ("trần trong mẫu") chỉ để xem.
    - Mức tăng chuyển được: r ước trên câu sinh của người đã gặp (web_zs), bỏ khỏi câu sinh của người chưa gặp (web).
- **Luật.**
  - **Câu 1.** Mỗi cách kr, mutb, mutb_t067, mutb_t1, tb3 so với web, theo cặp câu (246 câu):
    - Đạt khi Δ SECS ECAPA ≥ +0,02 với cận dưới > 0, Δ CER ≤ +0,5 điểm, và Δ SECS WavLM > 0.
    - ECAPA và WavLM ngược chiều, cả hai ngoài khoảng tin cậy: nghe trước khi quyết.
    - Cách đạt có Δ lớn nhất được nghe A/B mù 10 cặp, mỗi cặp một người, chọn bản giống audio mẫu hơn
      (`zs_chan_doan.py nghe-ab`). Áp dụng cho web nếu không thua nhiều hơn thắng.
    - tb3 đổi cả chế độ chọn giọng: nếu thắng thì phải qua rào G4 trước khi áp dụng. tb3 và một cách sinh cùng đạt: đo thêm
      tổ hợp trước khi áp dụng.
  - **Câu 2.** Trên cách C* (cách đạt tốt nhất của câu 1; không có thì web):
    - Làm thử vocoder zero-shot khi mức tăng nếu bỏ dấu vết (ước chéo) của C* ≥ +0,04, và mức tăng chuyển được ≥ +0,02 với
      cận dưới > 0. Bản thử: mel GTA chế độ zero-shot của khoảng 300 người `train_thu`, tinh chỉnh HiFi-GAN khoảng 10k bước,
      xét bằng G5; đạt thì mới làm bản 710 người.
    - Ngược lại: bỏ hướng vocoder zero-shot.
  - **Câu 3.** D = nét riêng (nen400_zs, đã gặp) − nét riêng (nen400, chưa gặp), tính theo điểm %:

    | D | Kết luận |
    |---|---|
    | ≥ 10 và cận dưới > 0 | Thiếu khái quát sang người lạ: thêm nhiều giọng (H2 lớn) là đòn bẩy đúng cho phần nét riêng |
    | < 5 và cận trên < 10 | Vẽ giọng kém cả với người đã gặp: giới hạn ở cỡ mô hình, thêm dữ liệu không đủ. Ghi là hạn chế, không đầu tư H2 |
    | còn lại | Chưa đủ để quyết |

  - **Đo phụ, không xét luật:**
    - nét riêng của chọn giọng (nen400_id, nen400_idam) so với zero-shot, trên cùng người đã gặp;
    - phổ mel sinh so với mel thật theo bốn dải tần (tỉ lệ phương sai theo thời gian, lệch mức trung bình), chỉ trên các
      khung có tiếng nói rõ.
- **Kiểm lặp lại.** nen400 trên 246 câu phải cho lại SECS ECAPA 0,628 của bước 3: cùng máy, cùng seed, và đường sinh mặc định
  đã được kiểm giống hệt từng bit (3.8.5).
- **Lưu ý khi đọc kết quả.** Với người đã gặp, câu đích và tâm giọng cùng đợt thu với dữ liệu train. Với người chưa gặp, tâm
  giọng lấy từ các câu test khác. Tỉ số nét riêng chia cho chính câu thật của từng tập nên bù phần lớn khác biệt này; nếu D
  gần ngưỡng thì đọc thận trọng.

**Kết quả vòng chẩn đoán (đo 11/12/2026 trên Colab T4).** Số đo ở `do_zs_chan_doan/bao_cao_chan_doan.md`. Kiểm lặp lại đạt:
nen400 cho SECS ECAPA 0,628, đúng như bước 3.

- **Câu 1: mutb_t1 đạt.** 246 câu, khoảng tin cậy 95 % theo câu.

  | Cách | SECS ECAPA | % giống | Δ SECS ECAPA | Δ SECS WavLM | Δ CER (điểm) | Kết quả |
  |---|---|---|---|---|---|---|
  | web | 0,624 | 55 | — | — | — (CER 1,5 %) | mốc |
  | kr | 0,606 | 51 | −0,018 ± 0,004 | +0,010 ± 0,002 | −0,3 ± 0,2 | hai thước ngược chiều: nghe |
  | mutb | 0,634 | 57 | +0,009 ± 0,005 | +0,001 ± 0,003 | −0,4 ± 0,2 | không đạt |
  | mutb_t067 | 0,642 | 59 | +0,018 ± 0,005 | +0,004 ± 0,003 | −0,3 ± 0,3 | không đạt |
  | mutb_t1 | 0,651 | 61 | +0,026 ± 0,006 | +0,006 ± 0,003 | +0,2 ± 0,3 | **đạt** |
  | tb3 | 0,635 | 57 | +0,010 ± 0,003 | +0,000 ± 0,002 | −0,2 ± 0,2 | không đạt |

  - Có guidance mu_tb thì độ giống tăng đều theo T: +0,009 (T 0,3), +0,018 (T 0,667), +0,026 (T 1,0).
  - Nghe A/B mù 10 cặp, mutb_t1 so với web, chọn bản giống audio mẫu hơn: 9 thắng, 0 thua, 1 hòa (p dấu ≈ 0,004).
  - Khử rè 0,02 có hai mặt. Với câu sinh, bỏ nó (kr) làm ECAPA giảm 0,018 nhưng WavLM tăng 0,010 và CER giảm 0,3 điểm. Với
    mel thật, nó làm SECS giảm từ 0,972 xuống 0,914 và nét riêng từ 97 % xuống 90 %.
  - **Nghe và độ rè.** Nhận xét của người nghe A/B: "có 1 cái rè, 1 cái nghe đỡ đỡ". Đo thêm trên CPU (Praat) cho 246 câu: HNR,
    CPPS và độ phẳng phổ 4–8 kHz ở khung có tiếng nói rõ. Mã `matcha_prep/zs_do_re.py`, số đo `do_zs_chan_doan/do_re.json`;
    phép đo này không vào luật.
    - mutb_t1 không nhiễu hơn web: HNR −0,2 ± 0,2 dB, CPPS −0,04 ± 0,06 dB, độ phẳng +0,003 ± 0,002.
    - Câu tệ nhất của web là câu của cặp 9 (sachnoi-Nam_Anh, `test-00000-of-00001_000026`). HNR của bản web là 3,9 dB, của
      câu thật 13,9 dB, của bản mutb_t1 9,9 dB. Đây là câu duy nhất của web thấp hơn câu thật quá 4 dB. Bản rè trong A/B nhiều
      khả năng là bản web của cặp này.
    - Cách rè rõ nhất là kr (bỏ khử rè): độ phẳng 4–8 kHz gấp 4 lần web, HNR thấp hơn web ở cả 25 người. Vì vậy giữ khử rè 0,02
      và không cần nghe kr.
  - **Đã áp vào web (11/12/2026).** `tools_vi/app.py` (hai cây giống hệt): chế độ audio mẫu tự chuyển sang T 1,0 + CFG w 2
    nhánh mu_tb (`SINH_ZERO_SHOT`); chọn giọng giữ T 0,3, không CFG.
    - Kiểm CPU: 13/13 phép kiểm với engine giả, gồm giá trị ban đầu, sự kiện đổi chế độ và tab So sánh. Một câu sinh bằng mô
      hình thật cho 3,7 s audio trong 3,5 s; CFG làm sinh zero-shot chậm gấp khoảng đôi.
    - Hợp đồng API của web TypeScript (`web/README.md`) có thêm `defaults_audio` và CFG cho chế độ audio. Giao diện sẽ đổi khi
      làm backend.
- **Câu 2: bỏ hướng vocoder zero-shot.** Trên C* = mutb_t1, mức tăng nếu bỏ dấu vết (ước chéo) chỉ +0,015 [+0,009; +0,021],
  dưới ngưỡng +0,04. Mức tăng chuyển được +0,053 [+0,042; +0,062] thì đạt, nhưng luật cần cả hai.
  - Dấu vết giọng máy giảm từ 19 % (web) xuống 10 % (mutb_t1). Mức này ngang phần HiFi-GAN universal với khử rè 0,02 để lại
    trên chính mel thật (12 %). Vậy phần lớn dấu vết của web đến từ cách sinh (T thấp, không guidance), không phải từ vocoder.
- **Câu 3: thiếu khái quát sang người lạ.** D = +17,2 [+9,9; +24,8] điểm. Cùng mô hình nền 400k và cùng cách sinh, nét riêng
  giữ được là 67 % với người đã gặp và 50 % với người chưa gặp. Theo luật, thêm nhiều giọng (H2 lớn) là đòn bẩy đúng cho phần
  nét riêng.
  - Cận dưới 9,9 sát ngưỡng 10, nên đọc thận trọng như lưu ý ở trên.
  - Đo phụ trên người đã gặp: chỉ ID kém zero-shot −2,4 [−4,0; −0,9] điểm nét riêng; ID cộng audio mẫu hơn +2,8 [+2,0; +3,6]
    điểm. Mô hình đã học giọng người train qua chính đường audio mẫu, ID thêm rất ít.
  - Ngay với người đã gặp, nét riêng cũng chỉ 67 %, trong khi F5 với người lạ giữ 83 %. Thêm giọng chỉ lấp được khoảng cách
    giữa người đã gặp và người chưa gặp. Muốn vượt mức 67 % thì cần cả cỡ mô hình (3b).
  - Bước 3 thêm 186 giọng (+25 %) mà không tăng. Cùng với câu 3, điều này cho thấy số giọng phải tăng nhiều lần (G2: ≥ 3 000
    người), không phải thêm vài trăm.
- **Đo phụ phổ mel (người chưa gặp).** Trên các khung có tiếng nói rõ, mel thật qua HiFi-GAN universal có khử rè 0,02 cho tỉ
  lệ phương sai theo thời gian ở 2–8 kHz là 2,6–2,7. Web thấp hơn mức đó (2,1–2,3), tức mịn hơn; mutb_t1 cao hơn (3,8–4,1),
  tức biến thiên hơn.
- **Sửa sau khi đo (cột không vào luật).** Cột "dấu vết giọng máy" của báo cáo đầu tính |r|² trên chính các câu, nên bị lệch
  lên: với 25 người, điểm nằm ở hoặc dưới cận dưới của khoảng bootstrap. Đã đổi sang bản ước chéo theo người, như cột mức
  tăng, rồi chạy lại phần phân tích tại nhà từ số đo Colab (khóa cache đổi theo đường dẫn, 5 031/5 031 bản ghi khớp). Các số
  luật dùng không đổi. Các số 22–30 % ở mục "Vì sao" là bản cũ, lệch lên nhiều nhất ở 5 người val_zs; bản ước chéo cho mô hình
  nền trên 25 người là 19 %.

**Phân tích độ phủ giọng (11/12/2026).** Làm sau khi nhóm nhận xét zero-shot trên web vẫn kém và hỏi lại vì sao lần ghép
viVoice với PhoAudiobook (bước 3) không tăng. Chạy CPU, chỉ dùng vector ECAPA đã đo; mã `matcha_prep/zs_phu_giong.py`, báo
cáo `do_zs_chan_doan/bao_cao_phu_giong.md`.

- **Định nghĩa.** Phủ1 của một người lạ là cos giữa tâm giọng thật của người đó và tâm của giọng train gần nhất. Giọng train
  là 200 người PhoAudiobook đã có tâm (6 câu `train_thu`) từ vòng chẩn đoán.
- **Zero-shot phụ thuộc mạnh vào giọng train gần nhất.**
  - Tương quan Spearman giữa phủ1 và SECS cặp, qua 25 người: +0,72 (nền 400k), +0,74 (web cũ), +0,71 (web mới); p hoán vị ≤
    0,0002.
  - Tính theo câu, với phủ1 của chính audio mẫu 3 s: +0,58.
  - 6 người phủ thấp nhất có SECS 0,530; 6 người phủ cao nhất 0,732.
  - Tức là mô hình vẽ tốt giọng giống giọng đã học, còn giọng lạ thì bị kéo về phía giọng quen.
- **Vì sao V (bước 3) không tăng.**
  - V quá nhỏ: giữ 176 kênh, 478 giờ. Hai kênh nhiều người đọc chiếm 25 % số giờ, 67 kênh dưới 1 giờ. Theo đường phủ dưới đây,
    thêm 25 % giọng chỉ đáng khoảng +0,007 SECS. Con số này khớp với số đo: +0,001 theo câu, +0,008 ± 0,010 theo người.
  - Giọng thêm vào không rơi vào chỗ thiếu. Những người tăng nhiều nhất ở V (Lê_Bảo_Quốc +0,059, Huu Chau +0,050, Hoàng_Tín
    +0,039, BBC +0,034) là người phủ thấp, nhưng gần như không có kênh viVoice nào gần họ (0–6 kênh, tâm kênh dưới 0,6).
  - Người có nhiều kênh viVoice gần thì phần câu giống nhất đã bị bỏ khi kiểm trùng, đúng luật.
  - Tương quan giữa phủ1 và Δ V − nền là −0,38 (p 0,065); có thể chỉ là hồi quy về trung bình.
  - Kết luận: V không bác bỏ H2 lớn. Nó chỉ cho thấy thêm vài trăm giọng YouTube là quá ít.
- **Ước H2 lớn theo đường phủ.**
  - Lấy mẫu con trong 200 giọng train: phủ1 trung bình tăng +0,025 mỗi lần gấp đôi số giọng (khớp trong khoảng 25–200). Độ
    dốc giảm dần: +0,029, +0,025, rồi +0,022.
  - Hệ số SECS theo phủ1 qua 25 người là +0,84. Đây là tương quan chéo (giọng phổ biến vừa phủ tốt vừa dễ vẽ), nên là cận
    trên lạc quan.
  - Ước so với 710 giọng hiện tại: 3 000 giọng cho +0,03 đến +0,044 SECS; 5 600 giọng (thêm VieSpeaker) cho +0,04 đến +0,064.
    Tức khoảng +7 đến +13 điểm % giống, với điều kiện giọng mới gần giọng người dùng như giọng PhoAudiobook. Giọng ngoài đời
    của VieSpeaker có thể kém liên quan, như viVoice.
  - Với giọng đã phủ tốt, phần thiếu nằm ở cỡ mô hình. 1/4 số câu có audio mẫu phủ cao nhất (phủ1 ≥ 0,65) đạt SECS 0,73,
    trong khi trần (câu thật với câu thật khác của cùng người) là 0,87, tức 84 % trần. 1/4 phủ thấp nhất đạt 0,57 trên trần
    0,81, tức 71 %. H2 lớn giúp giọng lạ là chính; với giọng phổ biến, nó giúp ít.
- **File thử của nhóm** (`zeroshot_nu.wav`, `zeroshot_nam.wav`): phủ1 0,653 và 0,649, cao hơn 73–78 % audio mẫu của bộ đo.
  Giọng thử không thuộc loại lạ, nên chỗ kém nằm ở giới hạn chung của mô hình.

**Bước Z3: đưa zero-shot lên ≥ 80 % giống** (_luật ghi 12/12/2026, trước khi viết mã và train. Cơ sở ở
`docs/NGHIEN_CUU_ZERO_SHOT.md`. Một lần thuê, có điểm dừng sớm._)

- **Đích cuối.** Zero-shot của cấu hình web sau Z3 đạt ≥ 80 % giống trên val_zs (125 câu), tức SECS ECAPA ≥ 0,746 với trần
  0,844 và sàn 0,356. Báo cáo thêm trên bộ 25 người. Web hiện tại: 0,689 (68 %).
- **Câu đo chung.** 246 câu của 25 người chưa gặp (val_zs và PAB-U), như vòng chẩn đoán. Cách sinh của web zero-shot: T 1,0,
  CFG w 2 kiểu mu_tb, K1, seed theo câu, 10 bước. Số đo: SECS cặp ECAPA (thước chính), SECS cặp WavLM-SV, CER
  PhoWhisper-medium. Khoảng tin cậy 95 % theo câu, so theo cặp câu. Sinh ở nhà, đo trên Colab.
- **Z3-0, sway sampling (không thuê máy, làm trước).**
  - Đổi lưới thời gian của bộ giải Euler thành t' = t + s·(cos(πt/2) − 1 + t), s = −1, như F5.
  - Hai cách: sway −1 với 10 bước và với 16 bước, đều trên `ct_abc` với cách sinh của web.
  - Đạt khi Δ SECS ECAPA so với web ≥ +0,01 (cận dưới > 0), Δ CER ≤ +0,5 điểm và Δ SECS WavLM > 0. Cách đạt có Δ lớn nhất
    được nghe A/B mù 10 cặp; không thua nhiều hơn thắng thì áp vào web.
  - **Kết quả (12/12/2026, `do_zs_z3/bao_cao_z3_z3_0.md`): không đạt.** Web 0,651 (val_zs 0,689, 68 %). Sway 10 bước:
    Δ SECS ECAPA +0,000 ± 0,001, Δ WavLM −0,000 ± 0,001, Δ CER −0,1 ± 0,1 điểm. Sway 16 bước: +0,001 ± 0,001,
    +0,001 ± 0,000, −0,0 ± 0,1. Audio của sway khác web thật (sai khác RMS dạng sóng 37–52 %), nên đây không phải lỗi
    mã: đổi lưới thời gian và số bước không đổi độ giống. Không nghe A/B; web giữ nguyên.
- **Z3-B, loss căn chỉnh giọng (TLA-SA).**
  - Hai nhánh, cùng công thức với V của bước 3: khởi tạo chỉ trọng số mô hình nền 400k, optimizer mới, lr 1e-4 cố định, batch
    32, EMA 0,9999, dữ liệu train PhoAudiobook như mô hình nền, tối đa 50k bước.
    - **K**: không thêm gì.
    - **S**: thêm loss căn chỉnh giọng.
  - Loss của S, theo TLA-SA:
    - Lấy đầu ra của 6 khối transformer trong decoder, trung bình theo thời gian chỉ trên vùng tính loss (bỏ vùng audio mẫu).
    - Mỗi khối qua một MLP nhỏ, rồi so cos với vector giọng của chính câu đó.
    - Trọng số giữa 6 khối do một MLP theo bước thời gian t sinh ra (softmax), cộng phạt entropy α = 0,01. Loss tổng =
      loss cũ + 0,5 × loss căn chỉnh. Lúc sinh không dùng phần này.
  - Vector giọng giám sát: `speechbrain/spkrec-resnet-voxceleb` (ResNet, VoxCeleb 1+2, EER 1,05 %). Mô hình này khác ECAPA và
    WavLM-SV dùng để đo, để thước đo vẫn độc lập. Vector được trừ trung bình của tập train rồi chuẩn hóa, như
    `trich_xvector.py`. Nếu trích trên máy thuê ước quá 3 giờ thì dùng x-vector của bước 2; quyết định này ghi lại khi chạy.
  - Đo bản EMA.
  - **Dừng sớm B1 (mốc 20k):** dừng cả hai nhánh nếu Δ SECS ECAPA (S − K) < +0,005, hoặc Δ CER (S − K) > +1,0 điểm. Ngược
    lại thì train tiếp cả hai tới 50k.
    - **Kết quả (14/12/2026, `do_zs_z3/bao_cao_z3_b1.md`): train tiếp.**
      - S − K: Δ SECS ECAPA +0,011 ± 0,005 (cận dưới > 0), Δ SECS WavLM +0,005 ± 0,003, Δ CER +0,2 ± 0,2 điểm.
      - Theo tập: val_zs +0,013 ± 0,006, PAB-U +0,008 ± 0,008.
      - Theo người: 18/25 người tăng, trung bình theo người +0,009 (gần với trung bình theo câu). Tăng nhiều nhất ở người khó
        (sachnoi-50_Nghệ_Sĩ-15-Ly Hung +0,056, Thy Lan +0,036); giảm sâu nhất chỉ −0,018 (Hải Khuê).
      - Mức tuyệt đối trên val_zs: K20 0,704 (71 %), S20 0,717 (74 %), web 0,689 (68 %).
  - **Luật B2 (mốc 50k):** đạt khi Δ SECS ECAPA (S − K) ≥ +0,02 với cận dưới > 0, Δ SECS WavLM > 0 và Δ CER ≤ +1,0 điểm. Đo
    phụ: S − nền 400k, tách val_zs và PAB-U, phân rã nét riêng và dấu vết.
  - **Sửa luật B2 (14/12/2026, sau B1 và trước khi có S50; nhóm quyết định):** không train K tới 50k.
    - Lý do: phần của riêng loss đã được đo có đối chứng ở B1 (S20 − K20 +0,011, cận dưới > 0). Việc cần quyết ở B2 là có
      dựng `ct_z3` từ S50 không, nên mốc so là mô hình nền 400k mà chuỗi hiện tại xuất phát.
    - Luật B2 mới: đạt khi Δ SECS ECAPA (S50 − nền 400k) ≥ +0,02 với cận dưới > 0, Δ SECS WavLM > 0 và Δ CER ≤ +1,0 điểm.
    - Đo phụ, không xét luật:
      - K20 − nền 400k: phần do train thêm với optimizer mới, lr cố định và EMA, không có loss mới;
      - S50 − S20: S còn tăng từ 20k tới 50k không.
    - Hệ quả: S50 − nền 400k gồm cả phần train thêm và EMA, không chỉ phần của loss. Báo cáo nói đúng như vậy; phần của
      riêng loss chỉ lấy từ B1.
    - **Kết quả (14/12/2026, `do_zs_z3/bao_cao_z3_b2.md`): không đạt.**
      - S50 − nền 400k: Δ SECS ECAPA +0,016 ± 0,006 (cận dưới > 0 nhưng dưới mức +0,02), Δ SECS WavLM +0,008 ± 0,003,
        Δ CER +0,3 ± 0,3 điểm.
      - Theo tập: val_zs +0,014 ± 0,007 (0,703 → 0,717, tức 71 → 74 %); PAB-U +0,019 ± 0,010.
      - Theo người: 20/25 người tăng, trung bình theo người +0,019. Tăng nhiều nhất ở người khó
        (sachnoi-50_Nghệ_Sĩ-15-Ly Hung +0,092, Chủ Tịch Hồ Chí Minh +0,082); giảm sâu nhất −0,022 (Lê Á Thi, Hoàng Mến).
      - Đo phụ: K20 − nền 400k +0,002 ± 0,004, tức train thêm với EMA gần như không thêm gì, nên phần tăng của S gần như
        do loss. S50 − S20 +0,004 ± 0,004 (khoảng tin cậy chứa 0): loss cho tác dụng trong 20k bước đầu rồi gần như dừng.
      - Mức tuyệt đối: S50 0,667 trên 246 câu; val_zs 0,717 (74 %), còn cách đích 0,746 (80 %) 0,029. Nền 400k và web
        bằng nhau trên 246 câu (0,651); riêng val_zs nền cao hơn web (0,703 so với 0,689).
      - Kết luận: không dựng `ct_z3`, dừng `pho_nen_c_z3` đã chạy trước, web giữ nguyên. Không đổi ngưỡng sau khi xem số đo.
  - **Đạt thì:**
    - tinh chỉnh lại 5 giọng từ S 50k theo công thức `ct_abc` (gọi là `ct_z3`);
    - `ct_z3` phải qua rào G4, tức chọn giọng không kém đi;
    - zero-shot của `ct_z3` được so với web hiện tại và nghe A/B trước khi lên web.
- **Z3-A, vocoder zero-shot (mở lại hướng 2).**
  - Mel GTA: dùng `ct_abc`, ở chế độ zero-shot, với cách sinh của web. ID rỗng; audio mẫu 3 s lấy từ một câu khác của cùng
    người; độ dài từng âm từ MAS trên mel thật. Lấy từ người của `train_thu`, 710 người, tối đa 20 câu mỗi người.
  - Tinh chỉnh HiFi-GAN V1 từ universal (bộ sinh cùng bộ phân biệt), batch 16, lr 1e-4, 50k bước, lưu mỗi 5k.
  - Đo trên cùng mel của 246 câu (seed theo câu nên mel trùng nhau): vocoder mới với khử rè 0,00025, so với universal với khử
    rè 0,02 (web hiện tại).
  - **Dừng sớm A1 (mốc 10k):** dừng nếu Δ SECS ECAPA < +0,005, hoặc Δ CER > +1,0 điểm.
    - **Kết quả (13/12/2026, `do_zs_z3/bao_cao_z3_a1.md`): train tiếp.**
      - Δ SECS ECAPA +0,006 ± 0,007, Δ SECS WavLM +0,009 ± 0,003, Δ CER +0,1 ± 0,2 điểm.
      - Theo tập: val_zs +0,021 ± 0,008 (0,689 → 0,710, tức 72 %); PAB-U −0,008 ± 0,011.
      - Theo người: 15/25 người tăng; trung bình theo người −0,001. Ở val_zs, 4/5 người tăng; riêng
        50_Nghệ_Sĩ-45-Thanh Hang tăng +0,059, bỏ người này thì val_zs còn khoảng +0,011. Ở PAB-U, 4 người giảm ≥ 0,06
        (sâu nhất Lê Bảo Quốc −0,114).
      - Nhóm giảm và nhóm tăng đều có giọng trầm lẫn giọng cao (cao độ trung vị 100–246 Hz), nên chỗ giảm không theo giới
        tính.
    - **Đo phụ ở A2 (ghi 13/12/2026, trước khi đo; không xét luật):** báo thêm Δ theo từng người và trung bình theo người.
      Lý do: 125/246 câu thuộc 5 người val_zs, nên trung bình theo câu nghiêng về 5 người này.
  - **Luật A2 (mốc 50k, luật G5):** đạt khi Δ SECS ECAPA ≥ +0,02 với cận dưới > 0, Δ CER ≤ +0,5 điểm và Δ SECS WavLM > 0.
    Sau đó nghe A/B mù 10 cặp (giống hơn), kèm ghi nhận rè; không thua nhiều hơn thắng thì dùng cho tab zero-shot.
    - **Kết quả (14/12/2026, `do_zs_z3/bao_cao_z3_a2.md`): không đạt.**
      - Δ SECS ECAPA +0,011 ± 0,006: cận dưới > 0 nhưng dưới mức +0,02. Δ SECS WavLM +0,006 ± 0,003, Δ CER +0,4 ± 0,2
        điểm (sát giới hạn +0,5).
      - Theo tập: val_zs +0,014 ± 0,009 (0,702, tức 71 %); PAB-U +0,008 ± 0,010.
      - Đo phụ theo người: 15/25 người tăng, trung bình theo người +0,008. Vẫn có người giảm sâu (Hoàng Tín −0,089, Hữu Châu
        −0,052). Nhiều người đổi chiều giữa 10k và 50k (BBC +0,035 → −0,046), tức tác dụng không ổn định theo giọng.
      - Kết luận: vocoder zero-shot không lên web, không nghe A/B, bỏ việc tinh chỉnh vocoder trên mel của `ct_z3`. Ghép
        cuối, nếu B2 đạt, dùng universal với khử rè 0,02. Không chọn lại mốc khác (15k–45k) sau khi đã xem số đo.
- **Ghép cuối.** Đo zero-shot của cấu hình web gộp các phần đạt (`ct_z3` nếu B đạt, vocoder mới nếu A đạt, sway nếu Z3-0
  đạt), so với đích 80 %. Nếu S và vocoder cùng đạt, vocoder được tinh chỉnh tiếp vài nghìn bước trên mel GTA của `ct_z3`,
  rồi đo lại theo luật A2.
- **Chưa tới 80 % sau ghép:** bước tiếp là train lại mô hình nền từ đầu, gộp các phần đã đạt cùng nhiều người nói hơn và
  audio mẫu 3–10 s. Luật của bước đó ghi sau.

**G2. Dữ liệu.**

- **Đạt** khi đủ các điều kiện:
  - ≥ 3 000 người và ≥ 2 000 giờ sau lọc.
  - Không còn rò rỉ với val_zs, PAB-U và tập dev mới.
  - Nghe kiểm 200 đoạn ngẫu nhiên: ≥ 95 % đúng một người nói và lời đúng.
- **Không đạt:** bổ sung nguồn trước khi train.

**G3. Mô hình nền mới (3a, rồi 3b nếu cần).**

- **Đạt** khi zero-shot ≥ 80 % giống trên 125 câu val_zs và trên tập dev 50 người, với CER ≤ audio thật + 1,0 điểm. PAB-U
  chỉ dùng để báo cáo.
- **Tách đóng góp.**
  - Phần của dữ liệu: so với mô hình ở G1 (cùng H1, 710 người).
  - Phần của cỡ mô hình: so 3b với 3a.
- **Chưa tới 80 % nhưng hơn mô hình hiện tại ≥ +0,05:** vẫn dùng, và báo cáo đúng mức đạt được.

**G4. Chọn giọng không kém đi.**

- **Phép so:** với web hiện tại (`ct_abc` + K1 + thẻ 2a), trên val 200 câu, bỏ câu có từ nước ngoài.
- **Rào như luật 1 của P3:**
  - Tỉ lệ độ dài trong 0,95–1,05.
  - SECS khác câu không giảm quá 0,01.
  - Lỗi mới tăng không quá 1,0 điểm (tính theo cận trên).
- **Thêm:**
  - Phân loại phong cách không giảm quá 2 điểm.
  - Nghe A/B 20 cặp không thua nhiều hơn thắng.
- **Không đạt:** không đưa mô hình mới lên web. Giữ nguyên tắc một mô hình, không ghép hai mô hình cho hai chế độ.

**G5. Vocoder.**

- Zero-shot: SECS cặp tăng ≥ +0,02 so với universal, CER tăng ≤ 0,5 điểm.
- Chọn giọng: không kém ft050k.

**G6. Nghe.**

- Khảo sát chấm độ giống giọng (thang 1–5) với ≥ 15 người, trên cùng bộ câu với số đo.
- Nghe A/B với zero-shot hiện tại: thắng nhiều hơn thua.

#### 3.8.5. Việc mã nguồn

**Phần của G1: xong 03/12/2026, đã kiểm CPU.** Hai cây mã (`matcha_overlay`, `_demo_moi`) giữ y hệt nhau.

| Phần | File | Việc |
|---|---|---|
| Decoder | `matcha/models/components/decoder.py` | 80 kênh mel cho sẵn vào hai lớp conv đầu tiên, khởi tạo 0 |
| Flow matching | `matcha/models/components/flow_matching.py` | Truyền mel cho sẵn (`cond`) khi train và khi sinh; nhánh không điều kiện của CFG có mel cho sẵn riêng |
| Mô hình | `matcha/models/matcha_tts.py` | `model.tien_to`: tạo mel cho sẵn, loss bỏ vùng cho sẵn; audio mẫu của bộ mã hóa cắt trong vùng cho sẵn |
| Dữ liệu | `matcha/data/text_mel_datamodule.py`, `matcha/data/tang_cuong.py` | `data.tien_to`: ba kiểu mẫu; `data.tang_cuong`: nhiễu, tiếng vang, lọc, chỉ trên vùng cho sẵn |
| Nguồn tăng cường | `tools_vi/chuan_bi_tang_cuong.py` | MUSAN noise và đáp ứng xung phòng nhỏ, vừa, đổi về 22 050 Hz, mono |
| EMA | `tools_vi/ema.py`, `tools_vi/xuat_ema.py` | Callback EMA lưu trong checkpoint; xuất bản EMA để đo |
| Nạp trọng số | `tools_vi/init_weights.py` | Mở rộng hai lớp conv đầu bằng 0 khi nạp mô hình cũ |
| Sinh | `tools_vi/synth_checkpoints.py`, `tools_vi/sinh_audio_mau.py` | `--tien-to cau` hoặc `cua_so`; MAS cho phần audio mẫu; `--loi-audio-mau` cho audio ngoài |
| Cấu hình | `configs/experiment/pho_nen_h1.yaml`, `pho_nen_h1_thuan.yaml` | G1; bản chỉ có H1 |
| Đo | `matcha_prep/zs_h1.py`, `matcha_prep/dong_goi_colab_zs.py --trinh zs_h1.py` | Luật G1; đo trên Colab |
| Kiểm thử | `tools_vi/kiem_thu_h1.py`, `tools_vi/chay_thu_h1_gpu.py` | 12 mục trên CPU; batch nặng nhất trên GPU máy thuê |

Kết quả kiểm thử CPU (03/12/2026):

1. `kiem_thu_h1.py` đạt 12/12 mục:
   - tắt mọi cờ mới thì datamodule, loss và câu sinh y hệt mã cũ đến từng bit;
   - mô hình H1 vừa nạp từ 400k sinh mel y hệt mô hình nền;
   - loss không tính trên vùng mel cho sẵn; vài bước train cho loss hữu hạn;
   - sinh với audio mẫu đặt trước chạy được, phần audio mẫu bị cắt đúng chỗ;
   - Trainer thật nạp 400k, lưu EMA và chạy tiếp được sau khi ngắt.
2. `kiem_thu_p3.py` (đường P3, 2b cũ) vẫn đạt mọi mục.
3. `chay_thu_h1_gpu.py` chạy trọn `matcha/train.py experiment=pho_nen_h1` trên CPU: mọi mẫu là câu ghép dài 24,8–24,9 s.
4. Tốc độ nạp dữ liệu, một luồng: 89 ms một mẫu (mẫu ghép 147 ms), so với 48 ms của mô hình nền. 12 worker cho khoảng 135
   mẫu/s, trong khi GPU cần khoảng 32.

**Chưa làm, chỉ làm sau G1:** H1b (cross-attention), tab zero-shot của `app.py` chép lời audio mẫu bằng PhoWhisper,
`pho_nen_v3` (nền mới), `ct_v3` (tinh chỉnh), các script dữ liệu H2.

**Phần của G1 lần 2 (H1 buộc): xong 07/12/2026, đã kiểm CPU.** Hai cây mã vẫn giữ y hệt nhau. Mọi thay đổi đều có cờ; tắt cờ
thì mã chạy y hệt G1.

| Phần | File | Việc |
|---|---|---|
| Mô hình | `matcha/models/matcha_tts.py`, `configs/model/matcha.yaml` | `model.tien_to.bo_giong_khi_co`: mẫu có mel cho sẵn thì bỏ ID và audio mẫu ở encoder. Ghi đè sau khi rút số ngẫu nhiên, nên thứ tự rút số không đổi |
| Flow matching | `matcha/models/components/flow_matching.py` | `thay_dau`: đặt lại vùng mel cho sẵn của x_t trước mỗi bước Euler |
| Sinh | `tools_vi/synth_checkpoints.py`, `tools_vi/sinh_audio_mau.py` | Mô hình buộc có mel cho sẵn thì encoder không nhận giọng; `--thay-dau` (hậu tố `-td`) |
| Cấu hình | `configs/experiment/pho_nen_h1_buoc.yaml` | G1 lần 2 |
| Chạy thử GPU | `tools_vi/chay_thu_h1_gpu.py --experiment pho_nen_h1_buoc` | Batch nặng nhất với cấu hình mới |
| Cổng sớm | `matcha_prep/kiem_dung_tien_to.py` | Chỉ số và phán quyết của luật cổng sớm |
| Đo | `matcha_prep/zs_h1.py --lan2`, `matcha_prep/dong_goi_colab_zs.py` | Cách sinh của G1 lần 2; báo cáo `bao_cao_g1_lan2.md` |
| Kiểm thử | `tools_vi/kiem_thu_h1_buoc.py` | 8 mục trên CPU |

Kết quả kiểm thử CPU (07/12/2026):

1. `kiem_thu_h1_buoc.py` đạt 8/8 mục:
   - tắt cờ thì mọi quyết định bỏ và loss mask của mẫu không có mel cho sẵn y hệt;
   - bật cờ thì mẫu có mel cho sẵn: encoder nhận ID rỗng, mặt nạ audio mẫu toàn 0, decoder nhận ID rỗng;
   - `thay_dau` đúng công thức ở từng bước, và `None` y hệt không truyền;
   - lúc sinh, encoder bỏ giọng đúng chỗ;
   - config và Trainer thật chạy được.
2. `kiem_thu_h1.py` vẫn đạt 12/12 mục, kể cả mục so từng bit với mã trước H1.
3. `zs_h1.py --lan2 sinh` chạy trọn trên CPU (2 câu, 6 cách sinh). `phan-tich` với số đo giả ra đúng `bao_cao_g1_lan2.md`.
4. `kiem_dung_tien_to.py` chạy trên mô hình H1 của G1 trong khoảng 3 phút mỗi checkpoint (50 cặp, 8 luồng), cho các mức tham
   chiếu ghi ở 3.8.4.

**Phần của bước 2 (vector người nói, audio mẫu dài): xong 08/12/2026, đã kiểm CPU.** Hai cây mã vẫn giữ y hệt nhau. Mọi thay
đổi đều có cờ; tắt cờ thì mã chạy như cũ.

| Phần | File | Việc |
|---|---|---|
| Mô hình | `matcha/models/matcha_tts.py`, `configs/model/matcha.yaml` | `model.vector_ngoai`: lớp chiếu khởi tạo 0 cộng vào embedding ID; `forward` nhận `sv` và `am_ngoai_len` (audio mẫu ngoài dài thay đổi, kèm mặt nạ) |
| Dữ liệu | `matcha/data/text_mel_datamodule.py` | `data.vector_ngoai`: vector của câu khác cùng người; `data.audio_mau_dai`: đoạn 3–10 s trong câu khác cùng người; gộp batch có đệm |
| Nạp trọng số | `tools_vi/init_weights.py` | Cho thiếu đủ lớp chiếu vector (phải bằng 0) khi nạp mô hình nền |
| Sinh | `tools_vi/synth_checkpoints.py`, `tools_vi/sinh_audio_mau.py` | `vector_ngoai`; `--vector-ngoai` (hậu tố `_vn`); audio mẫu dài dùng `--giay-audio-mau` sẵn có |
| x-vector | `tools_vi/trich_xvector.py` | Trích, trừ trung bình của tập train (`tb.npy`), chuẩn hóa L2 |
| Cấu hình | `configs/experiment/pho_nen_sv.yaml`, `pho_nen_am_dai.yaml` | Thử nghiệm B, C |
| Đo | `matcha_prep/zs_buoc2.py`, `matcha_prep/dong_goi_colab_zs.py --trinh zs_buoc2.py` | Luật bước 2; luật cuối bằng `--moc 099999_ema --luat cuoi` |
| Kiểm thử | `tools_vi/kiem_thu_buoc2.py` | 8 mục trên CPU |

Kết quả kiểm thử CPU (08/12/2026):

1. `kiem_thu_buoc2.py` đạt 8/8 mục:
   - tắt cờ thì datamodule ra mẫu y hệt;
   - mỗi mẫu nhận vector của một câu khác cùng người (24/24 mẫu);
   - đoạn audio mẫu dài lấy đúng từ câu khác cùng người;
   - mặt nạ encoder đúng độ dài của từng mẫu;
   - khi mọi độ dài bằng 3 s thì y hệt đường độ dài cố định;
   - lớp chiếu bằng 0 nên mô hình vừa nạp sinh y hệt mô hình nền;
   - config, Trainer thật và lệnh sinh đều chạy được.
2. `kiem_thu_h1.py` vẫn đạt 12/12 mục và `kiem_thu_h1_buoc.py` vẫn đạt 8/8 mục.
3. `trich_xvector.py` (env danh_gia, CPU) trên 9 câu của 3 người:
   - sau khi trừ trung bình, cos cùng người 0,646, khác người −0,368;
   - trước khi trừ là 0,987 và 0,947.
4. `zs_buoc2.py`: chạy trọn `xvector`, `sinh` (6 cách, 2 câu, CPU), và `phan-tich` với số đo giả.
5. Dừng ở 20k bằng `trainer.max_steps=20000` trên dòng lệnh (A, B; config vẫn để 100 000):
   - với Lightning 2.4.0, dừng ở `max_steps` vẫn ghi mốc `…_step=019999.ckpt`;
   - resume với `max_steps` lớn hơn thì chạy tiếp đúng bước, đúng tên file.
6. C chạy batch 16 × cộng dồn 2 (`data.batch_size=16 ++trainer.accumulate_grad_batches=2 trainer.val_check_interval=10000`).
   Đã thử với Lightning 2.4.0 và `tools_vi/ema.py` (09/12/2026):
   - mốc vẫn tên `…_step=019999.ckpt`;
   - EMA cập nhật một lần mỗi bước optimizer;
   - validation mỗi 5 000 bước;
   - resume chạy tiếp đúng bước. Bước đầu sau resume chỉ dùng một batch nhỏ, không đáng kể.

**Phần của bước 3 (H2 thử nhỏ, viVoice): mã dữ liệu và config xong 09/12/2026, đã kiểm CPU.** Không đổi mô hình hay datamodule.

| Phần | File | Việc |
|---|---|---|
| Dựng dữ liệu | `matcha_prep/build_vivoice.py` | `--khao-sat` (độ dài, số giờ theo cửa sổ, kênh, văn bản, thử IPA); dựng: 22 050 Hz, −20 LUFS theo kênh, IPA, lọc như PhoAudiobook, ID theo kênh (`matcha_prep/speakers_vivoice.tsv`). Đọc parquet theo lô |
| Chống rò rỉ, ghép filelist | `matcha_prep/kiem_trung_vivoice.py` | ECAPA mọi câu viVoice (theo lô, GPU nếu có; lưu `nhung_ecapa.npz` để chỉnh ngưỡng không phải nhúng lại) so với tâm 25 người đo; bỏ câu (≥ min(p5 cùng người, p99,9 khác người)); bỏ cả kênh khi ≥ 10 % số câu bị bỏ; ghi `train_h2.txt` = PhoAudiobook + viVoice còn lại |
| Cấu hình | `configs/experiment/pho_nen_h2_vv.yaml`; `pho_nen_h2_dc.yaml` giữ lại | V; K chỉ dùng nếu nhóm quyết train sau |
| Đo | `matcha_prep/zs_h2.py`, `matcha_prep/dong_goi_colab_zs.py --trinh zs_h2.py` | Câu val_zs của G1 (125) + PAB-U (121), 25 người; sinh `nen400`, `v25`, `v50` (EMA), `v50tho` (thô); `k25`, `k50` chỉ khi có checkpoint; luật V 50k − nền 400k, chặn bằng bản thô; báo riêng val_zs, PAB-U, từng người. Gói Colab thêm wav PAB-U (`wavs/test`) |
| Runbook | `matcha_prep/THUE_MAY.md` mục 18 | Chỉ V; viVoice tải trong lúc dựng PhoAudiobook; `nen400` sinh ở nhà trong lúc V train |
| Kiểm thử | `matcha_prep/kiem_thu_vivoice.py` | 11 mục trên CPU, viVoice giả |

1. `kiem_thu_vivoice.py` (Python gốc của Anaconda, CPU) đạt 11/11 mục (bản đầu 10 mục; thêm mức câu sau khảo sát; luật kênh
   theo tỉ lệ câu sau khi chạy trên dữ liệu thật):
   - khảo sát đọc đúng 24 kHz, 7 kênh;
   - đủ 6 lý do loại cùng loại ngoài cửa sổ;
   - filelist `wav|ID|IPA`; wav 22 050 Hz mono PCM_16, dài 5–15 s;
   - mỗi kênh một ID, cấp từ 810 theo thứ tự tên;
   - độ to trung vị mỗi kênh −20,0 LUFS;
   - dựng lại không ghi lại wav nào, filelist và bảng ID y hệt;
   - kênh mới nhận ID kế tiếp, kênh cũ giữ ID cũ;
   - mức kênh bỏ đúng kênh cài giọng thật của một người val_zs: mọi câu của nó bị mức câu bắt, độ giống tới 0,96;
   - mức câu, trong một kênh nhiều giọng (30 câu của sáu người train PhoAudiobook, 2 câu của một người val_zs): bắt đủ 2 câu
     đã cài, không bỏ nhầm câu giọng thật nào; kênh không bị bỏ (6 % < 10 %). Kênh tiếng tổng hợp không bị bỏ câu nào;
   - `train_h2.txt` đúng số dòng.
2. Hydra ghép K và V: chỉ khác `run_name`, `tags`, filelist train, tên checkpoint. Mọi thông số train khác y hệt.
3. Mốc đọc ngưỡng kiểm trùng trên 25 người đo thật:

   | Mức | Cùng người | Khác người |
   |---|---|---|
   | Kênh (tâm với tâm) | hai nửa số câu: min 0,668, trung vị 0,960 | max 0,721, p95 0,589 |
   | Câu (câu với tâm) | p5 0,815, trung vị 0,910 | max 0,711, p99 0,638 |

   - Ở mức câu, hai nhóm tách hẳn nhau. Ngưỡng câu = min(0,815; 0,701) = 0,701.
   - Tâm với tâm không dùng để quyết (xem mục 3.8.4, "Chống rò rỉ").
   - Báo cáo in 10 kênh có tỉ lệ câu bị bỏ cao nhất, và số câu bị bỏ theo từng người đo, để xem trước khi train V.

4. `zs_h2.py` chạy thử trên CPU (09/12/2026, checkpoint thay thế, 6 câu; chạy lại sau khi sửa luật, 4 cách):
   - bảng câu đúng 125 câu val_zs của G1 cộng 121 câu PAB-U (20 người, không câu nào có từ nước ngoài);
   - `sinh` bỏ qua cách đã đủ, báo lỗi khi hai cách trùng checkpoint, chỉ báo thiếu checkpoint của V (không báo thiếu K);
   - `phan-tich` với số đo giả ra đúng năm kết luận:
     - V tăng nhiều, bản thô cũng tăng: "Đạt";
     - bản EMA tăng nhiều nhưng bản thô giảm: nhóm quyết, có thể chỉ do EMA;
     - tăng chắc nhưng dưới +0,02: nhóm quyết;
     - V như nền: "điểm dừng C";
     - ECAPA tăng, WavLM-SV giảm: nghe trước khi quyết;
   - gói Colab có đủ 121 wav PAB-U, không thiếu wav nào mà bảng câu trỏ tới; notebook gọi đúng `zs_h2.py do`, `phan-tich`.
5. `build_vivoice.py` trên 3 file viVoice thật (26 s, 3 tiến trình): 2 084 câu, 4,34 giờ (50 % số giờ, ước cả bộ khoảng 510
   giờ); 165 kênh còn câu, ID 810–974; độ to theo kênh từ −7,3 đến +11,0 dB, không mẫu nào bị cắt biên độ.
6. `kiem_trung_vivoice.py` trên 2 084 câu đó (CPU, 21 phút; máy thuê dùng GPU):
   - bỏ 8,2 % câu (số liệu ở mục 3.8.4, "Chống rò rỉ");
   - chạy lại với ngưỡng khác dùng `nhung_ecapa.npz`, chỉ vài giây.

Mã, kiểm thử và runbook của bước 3 đã xong. Đã thuê máy theo `THUE_MAY.md` mục 18 và đo xong 10/12/2026; kết quả ở mục
3.8.4.

**Phần của vòng chẩn đoán sau bước 3: xong 11/12/2026, đã kiểm CPU.** Hai cây mã giữ y hệt nhau.

| Phần | File | Việc |
|---|---|---|
| Sinh | `tools_vi/sinh_audio_mau.py` | `--chi-dich` (chỉ các id trong file làm câu đích; mọi câu vẫn làm được nguồn audio mẫu), `--che-do id / id_audio` (chọn giọng cho người PhoAudiobook, hậu tố `_cdid` / `_cdidam`), `--chep-lai` (mel thật qua vocoder, thư mục `chep_lai[_kr<v>]`) |
| Trung bình trọng số | `tools_vi/trung_binh_ckpt.py` | trung bình mọi tensor số thực của vài checkpoint cùng một lần train; bỏ optimizer, giữ hyper_parameters |
| Driver | `matcha_prep/zs_chan_doan.py` | `sinh` (dựng câu đo, tạo `ct_abc_tb3_009999_014999_019999.ckpt`, 13 cách sinh), `do` (Colab), `phan-tich` (luật câu 1–3, phân rã, phổ mel), `nghe-ab` (trang A/B có audio mẫu) |
| Đóng gói | `matcha_prep/dong_goi_colab_zs.py` | `--trinh zs_chan_doan.py` |

Kiểm thử CPU (11/12/2026):

1. Trung bình hai bản của cùng một checkpoint cho lại đúng từng tensor; bản trung bình nạp được bằng
   `MatchaTTS.load_from_checkpoint`; trung bình hai checkpoint khác nhau đúng bằng trung bình cộng.
2. Đường sinh mặc định không đổi: cùng 2 câu, cấu hình web, bản trước và sau khi sửa `sinh_audio_mau.py` cho file wav và
   `cap.tsv` giống hệt từng byte.
3. Chạy thử đủ ba bước trên 2 người chưa gặp × 2 câu và 2 người đã gặp: 9 cách sinh ra đúng tên thư mục mà driver chờ; chế độ
   chỉ ID dùng đúng ID của người (101, 112); `do` (env danh_gia) và `phan-tich` chạy hết, báo cáo đủ các mục.
4. Hàm phổ mel: bản chép lại khử rè 0,00025 lệch mức khoảng −0,5 dB và tỉ lệ phương sai khoảng 1,0 so với audio thật, đúng
   như phải thế. Bản chép lại khử rè 0,02 lệch −4 đến −14 dB ở các dải, ngay trong khung có tiếng nói: dấu hiệu khử rè 0,02 tự
   nó làm méo phổ (cách `kr` của câu 1 đo đúng điều này).
5. Trang A/B dựng đúng (thử với 2 cặp, mỗi cặp một người, có audio mẫu); gói Colab có đủ `val_zs/` và `da_gap/`, đường dẫn bảng câu đổi sang
   `/content/Final`, notebook gọi đúng `zs_chan_doan.py do`, `phan-tich`.

Sau khi đo (11/12/2026):

| Phần | File | Việc |
|---|---|---|
| Phân tích | `matcha_prep/zs_chan_doan.py` | cột "dấu vết giọng máy" đổi sang ước chéo theo người (`PhanRa.t_cheo`); chạy lại `phan-tich` tại nhà cho đúng báo cáo Colab, trừ dòng giờ, trước khi sửa |
| Độ rè | `matcha_prep/zs_do_re.py` | HNR, CPPS, độ phẳng 4–8 kHz cho 9 cách × 246 câu và các cặp A/B (CPU, khoảng 25 phút); số đo `do_zs_chan_doan/do_re.json` |
| Web | `tools_vi/app.py` | `SINH_ZERO_SHOT`: chế độ audio mẫu tự chuyển T 1,0 + CFG w 2 mu_tb; tab So sánh giọng dùng cách sinh của chọn giọng |
| Hợp đồng web | `web/README.md` | `defaults_audio`, CFG cho chế độ audio |

Muốn chạy lại `phan-tich` tại nhà từ số đo Colab, cần đổi khóa cache: khóa gồm đường dẫn tuyệt đối, cỡ và thời điểm sửa của
file. `matcha_prep/doi_khoa_cache_colab.py` khớp các bản ghi theo đường dẫn tương đối và cỡ byte, rồi ghi vào
`do_zs_chan_doan/do/dac_trung.jsonl`; thư mục `do/` không vào gói Colab.

**Phần của bước Z3: xong 12/12/2026, đã kiểm CPU.** Hai cây mã giữ y hệt nhau. Mọi thay đổi đều có cờ; tắt cờ thì đường
train và đường sinh y hệt trước.

| Phần | File | Việc |
|---|---|---|
| Sway | `flow_matching.py` (`CFM.forward(sway=…)`), `matcha_tts.synthesise`, `tools_vi/synth_checkpoints.py`, `tools_vi/sinh_audio_mau.py --sway` | lưới thời gian Euler t' = t + s·(cos(πt/2) − 1 + t); s = 0 giữ lưới cũ; hậu tố thư mục `_sw<s>` |
| Gom đặc trưng | `matcha/models/components/decoder.py` | `gom_giong`: trung bình có mặt nạ (fp32) đầu ra 6 khối transformer của U-Net, chỉ trên vùng tính loss |
| Loss căn chỉnh | `matcha_tts.py` (`CauHinhTLASA`, `CanChinhGiong`), `flow_matching.compute_loss(gom=True)`, `baselightningmodule.get_losses` | mỗi khối qua một MLP rồi so cos với vector đích; trọng số khối là softmax từ MLP theo t, phạt entropy α; `tla_loss` = hệ số × (Σ w·(1 − cos) − α·H); chỉ dùng khi train |
| Dữ liệu | `matcha/data/text_mel_datamodule.py` (`CauHinhMucTieuGiong`) | vector đích của chính câu (npy + chỉ mục theo đường dẫn wav), chỉ tập train; thiếu vector thì báo lỗi |
| Vector đích | `tools_vi/trich_xvector.py --nguon speechbrain/spkrec-resnet-voxceleb` | ResNet 256 chiều, trừ trung bình tập train rồi chuẩn hóa; `--gioi-han` để đo tốc độ |
| Nạp trọng số | `tools_vi/init_weights.py` | cho phép thiếu đủ bộ đầu TLA-SA (khởi tạo mới); checkpoint có đầu TLA-SA mà mô hình không bật thì bỏ đầu đó |
| Config | `configs/model/matcha.yaml` (`tla_sa`), `configs/experiment/pho_nen_z3_{k,s}.yaml`, `pho_nen_c_z3.yaml`, `ct_abc_z3.yaml` | K = `pho_nen_h2_dc` khác tên; S = K + TLA-SA + đích ResNet; chuỗi `ct_z3` = `pho_nen_c_moi`, `ct_abc_moi`, chỉ khác tên và điểm khởi tạo |
| Mel GTA zero-shot | `tools_vi/gta_mel.py --che-do audio` | ID rỗng; audio mẫu 3 s từ câu khác của cùng người (chọn bằng seed theo id câu, ghi ở `audio_mau_nguon.tsv`); CFG mu_tb; `--moi-nguoi`, `--ten-tsv` |
| Nhãn vocoder | `tools_vi/sinh_audio_mau.py --nhan-vocoder` | tên thư mục ghi nhãn vocoder tinh chỉnh (`_hifigan_ft-<nhãn>`) |
| Xem loss | `tools_vi/xem_loss.py` | đọc tensorboard, trung bình loss train theo khúc bước (kiểm `tla_loss` trên máy thuê) |
| Driver | `matcha_prep/zs_z3.py` | `sinh`, `do`, `phan-tich`, `nghe-ab` theo vòng `--pha` (z3_0, a1, b1, b2, a2, ghep); dùng lại số đo của vòng trước |
| Đóng gói | `matcha_prep/dong_goi_colab_zs.py` | `--trinh zs_z3.py --pha …` |
| Runbook | `matcha_prep/THUE_MAY.md` mục 19 | một lần thuê; thứ tự việc trên GPU; dừng sớm A1, B1 |

Kiểm thử CPU (12/12/2026, `tools_vi/kiem_thu_z3.py`, đạt cả 9 mục, khoảng 4 phút):

1. Cấu hình: cờ mới mặc định tắt; giá trị sai bị từ chối.
2. Sway: s = 0 cho kết quả y hệt khi không truyền; s = −1 cho đúng lưới 1 − cos(πt/2).
3. `compute_loss` khi tắt gom đúng công thức cũ; khi bật thì cùng loss, thêm 6 nhóm đặc trưng; đầu ra decoder không đổi.
4. Datamodule: mỗi câu nhận đúng vector của mình; thiếu vector bị từ chối.
5. S nạp mô hình nền 400k thì sinh y hệt mô hình nền; `tla_loss` hữu hạn và có gradient tới decoder.
6. Chỉ train đầu TLA-SA vài bước trên một batch: loss căn chỉnh giảm (0,488 → 0,013).
7. Config K, S và chuỗi `ct_z3` dựng được, khác bản gốc đúng chỗ đã định.
8. Lightning thật 3 bước cho K và S (InitWeights, EMA, checkpoint); bản EMA của S sinh được theo cách sinh của web, có sway.
9. Bản EMA của S nạp được vào mô hình không bật TLA-SA (đầu TLA-SA bị bỏ).

Kiểm thêm:

- Sinh lại 6 câu web sau khi sửa mã: giống hệt từng byte với trước khi sửa.
- Chạy thử Z3-0 thu nhỏ đủ bốn lệnh (`sinh`, `do`, `phan-tich`, `nghe-ab`) và gói Colab.
- Mel GTA zero-shot trên 6 câu: dài đúng bằng mel thật, tương quan năng lượng khoảng 0,98; `train_hifigan.py` chạy 2 bước
  trên đó.
- `trich_xvector.py` với ResNet trên 40 câu: vector 256 chiều; cos trung bình thô 0,27, sau khi trừ trung bình 0,00.

Để sau, chỉ khi luật tương ứng đạt: thêm nhãn của `ct_abc_z3` và của vocoder ghép vào `zs_z3.py` (vòng ghep); cho bộ đo G4
nhận tên `ct_abc_z3`.

#### 3.8.6. Chi phí ước tính (để tham khảo)

| Việc | Máy | Ước |
|---|---|---|
| Mã H1 và kiểm thử | Máy nhà, CPU | Vài ngày làm việc |
| G1: dựng lại PhoAudiobook (3–4 giờ), train 100k bước (khoảng 16–20 giờ), đo ở nhà và Colab | RTX 3090 thuê | Khoảng 25 giờ |
| G1 lần 2: dựng dữ liệu 3–4 giờ; tới cổng sớm 20k khoảng 3,5–4,5 giờ; nếu qua cổng thì thêm 80k bước, 14–19 giờ | RTX 3090 thuê | 7–9 giờ nếu dừng ở cổng; 21–27 giờ nếu chạy đủ |
| Bước 2 (thay cho lần thuê riêng của G1 lần 2): dựng dữ liệu 3–4 giờ; ba thử nghiệm 20k, mỗi cái 3–4,5 giờ; chờ đo 1–2 giờ; nếu có thử nghiệm thắng thì thêm 80k bước, 13–18 giờ | RTX 3090 thuê | 15–19 giờ nếu không thử nghiệm nào thắng; 28–37 giờ nếu chạy đủ |
| Bước 3, H2 thử nhỏ (chỉ V): dựng PhoAudiobook và viVoice 4–5 giờ, train V 50k bước 8–9,5 giờ, đo ở nhà và Colab | RTX 3090 thuê, đĩa ≥ 800 GB | Khoảng 12–15 giờ |
| H2: xử lý 2 000–3 000 giờ (hai ASR là phần nặng nhất) | GPU thuê, đĩa khoảng 1 TB | Khoảng 100–250 giờ GPU |
| 3a: cùng cỡ, train tiếp trên dữ liệu mới | RTX 3090 hoặc A100 | Khoảng 2–4 ngày |
| 3b (nếu cần): mô hình lớn hơn, train từ đầu | GPU loại A100 | Khoảng 1–2 tuần |
| G4: bộ độ dài, tinh chỉnh 5 giọng | RTX 3090 | Khoảng 10 giờ |
| G5: vocoder | RTX 3090 | Khoảng 10–15 giờ |
| G6: web, khảo sát nghe | Máy nhà | — |

#### 3.8.7. Rủi ro

| Rủi ro | Cách giảm |
|---|---|
| Mel cho sẵn khiến mô hình chép cả nhiễu, tiếng vang của audio mẫu | Tăng cường chỉ trên audio mẫu (H3); khử nhiễu audio tải lên |
| ASR chép sai lời audio mẫu, phần đầu bị căn sai | Khi train dùng lời do ASR tạo (có sai như thật); dự phòng H1b không cần lời |
| Chế độ chọn giọng kém đi | Rào G4; không đạt thì không thay mô hình |
| Giấy phép dữ liệu | Chỉ dùng nguồn có giấy phép nghiên cứu hoặc đã xin phép; không phát hành dữ liệu, mô hình |
| Người trong dữ liệu mới trùng người trong tập đo | Bước chống rò rỉ của H2 |
| Sinh chậm hơn (thêm phần audio mẫu; có thể mô hình lớn hơn) | Đo RTF ở G3, G4; demo chạy trên GPU |
| 5 người của val_zs quá ít để quyết | Thêm tập dev 50 người từ dữ liệu mới |
| Kể cả khi bị buộc, decoder vẫn không học được giọng từ mel cho sẵn (G1 lần 2) | Cổng sớm ở 20k–30k: dừng sớm, chuyển sang H2 |

#### 3.8.8. Ảnh hưởng tới khóa luận

- **Hướng đề tài không đổi.** Đóng góp thêm hai phần:
  - Decoder nhận audio mẫu (H1), có đối chứng ở G1.
  - Một tập dữ liệu tiếng Việt nhiều người nói, cùng quy trình dựng.
- **Câu hỏi nghiên cứu.** RQ1 thêm H1. RQ4 đo lại cả hai chế độ trên mô hình mới.
- **Báo cáo.**
  - Chương 2: thêm lý thuyết điều kiện bằng mel cho sẵn [35, 37].
  - Chương 3: viết lại 3.1 (kiến trúc), 3.2 (dữ liệu), 3.3 (vocoder).
  - Chương 4: đo lại toàn bộ.
- **Mốc so.** Mô hình hiện tại và các số đo Z1, Z2 giữ làm mốc so.

#### 3.8.9. Cần nhóm quyết

_Đã quyết 03/12/2026: làm G1 trước (câu 2); H1 cùng phần rẻ của H3 chạy chung một lần train. H2 tùy kết quả G1, H4 làm sau
cùng. Câu 1, 3, 4, 5 quyết sau G1._

_07/12/2026: G1 không đạt. Nhóm giao chọn cách làm tốt nhất. Đã chọn G1 lần 2 (H1 buộc, có cổng sớm) thay cho H1b, vì phép
kiểm cho thấy chỗ hỏng nằm ở công thức train chứ không ở cách ghép mel. Chuẩn bị H2 song song (câu 2 nay là "làm song song").
Câu 3, 4, 5 quyết khi có danh sách nguồn H2._

_10/12/2026: bước 3 không đạt (điểm dừng C), dừng H2 theo luật đã chốt. Câu 3, 4, 5 chỉ cần quyết nếu nhóm vẫn muốn làm H2
lớn. Mục 3.8.8 viết lại sau khi nhóm chọn hướng tiếp theo._

_11/12/2026: nhóm đồng ý làm vòng chẩn đoán (3.8.4) trước khi chọn hướng; câu 3 của vòng đó trả lời trực tiếp nên làm H2 lớn
hay không._

_11/12/2026, sau vòng chẩn đoán: câu 1 đã áp vào web, câu 2 đóng hướng vocoder zero-shot. Câu 3 trả lời "có nên làm H2 lớn":
có, nếu nhóm chấp nhận dựng dữ liệu ≥ 3 000 người (G2) rồi train lại (3a; thêm 3b nếu muốn vượt mức của người đã gặp). Nếu
làm thì cần quyết câu 3, 4, 5 dưới đây._

1. Có đi theo hướng này không (H1–H4, train lại mô hình nền)?
2. Làm bước 1 (G1) trước rồi mới đầu tư vào dữ liệu H2, hay làm song song ngay?
3. Những nguồn dữ liệu nào chấp nhận được về giấy phép?
4. Có chấp nhận thuê GPU nhiều ngày (3a), và có thể 1–2 tuần loại A100 (3b)?
5. Nếu cần mô hình lớn hơn thì có chấp nhận sinh chậm hơn trên CPU không?

---

## 4. Trụ 2: dữ liệu

_14/12/2026, nhóm chốt: làm lại giọng đích. Dữ liệu mới chất lượng cao do nhóm chọn (bàn riêng). Mô hình đi lại đúng chuỗi cũ
nhưng trên nền 400k: bộ độ dài C (`pho_nen_c_moi`, đã có mốc 25 000 có optimizer, train tiếp tới 50 000) → tinh chỉnh giọng
đích theo công thức `ct_abc` → mel GTA → tinh chỉnh HiFi-GAN. Mô hình nền chỉ học PhoAudiobook, chưa gặp giọng dự án nào._

_19/12/2026, nhóm duyệt:_
- _Dữ liệu giọng đích lấy từ checkpoint Clean12 (`Pipeline_data/`, Hub `thanhtai111/MatchaVN-Clean12`, phiên `first1`), không
  dùng bản xuất của pipeline. Bộ chuyển `matcha_prep/dung_clean12.py` (kiểm thử `kiem_thu_clean12.py`) dựng
  `data/clean12`: 12 giọng, 6 phong cách × 2, ID 50–61. Có thể thêm Trần Vân (62) và Duy Ly (63)._
  - _Lấy lại Phi Tùng, Tuấn Anh, Nguyễn Huy. Tâm ECAPA của 13–15 là 0,73, của 14–15 là 0,71; cùng người qua hai bản
    ghi là 0,90–0,94. Từ nay coi là cùng người khi từ 0,85 trở lên._
  - _Khử trùng nội dung giữa các bản ghi và chặn val trùng train. Val tối thiểu 20 câu mỗi giọng. Lọc từ lạ như dữ liệu nền._
  - _Chèn dấu phẩy và dấu chấm theo khoảng lặng, vì lời PhoWhisper gần như không có dấu giữa câu. Ngưỡng chọn trên
    PhoAudiobook theo F1 phẩy/chấm và chốt ở `nguong.json` trước khi train._
- _Bỏ bước train tiếp `pho_nen_c_moi` lên 50 000. Loss val của bộ độ dài phẳng từ 5k (0,589 → 0,586 ở 25k), nên khởi tạo
  `ct_moi` từ `last.ckpt` mốc 25 000._
- _Câu dự án lặp ×1 trong `train.txt`, thay ×2 như `ct_abc`. Số bước tính để mỗi câu dự án vẫn được xem khoảng 33 lần,
  ghi vào `configs/experiment/ct_moi.yaml`._
- _Chọn mốc `ct_moi` (viết trước khi đo, nhóm duyệt tối 19/12/2026). `ct_moi` train xong 35 000 bước, 7 mốc 5k … 35k. Loss
  val không dùng để chọn: thấp nhất ở 15k (1,796) rồi đi ngang 1,80–1,81, mà loss flow matching nhiễu. Đo ở máy nhà bằng
  `matcha_prep/do_ct_moi.sh`, luật trong `matcha_prep/chon_moc_ct_moi.py`:_
  1. _Chọn mốc trên val Clean12 (399 câu, 12 giọng), chế độ chọn giọng như web: ID + audio mẫu cố định (cột `audio_mau` của
     `speakers.tsv`), T 0,3, K1, không CFG, HiFi-GAN universal cho mọi mốc. Mốc hợp lệ khi tỉ lệ độ dài sinh/thật trong
     0,95–1,05 và SECS cặp không thấp hơn SECS cặp cao nhất quá 0,01. Lấy CER (PhoWhisper-large) thấp nhất; các mốc kém
     dưới 0,3 điểm thì lấy mốc sớm nhất. Không mốc nào có độ dài đạt thì bỏ điều kiện độ dài (chỉnh bằng `length_scale`).
  2. _Rào zero-shot (luật 6 của P3) trên mốc đã chọn: val_zs 141 câu, cách sinh zero-shot của web (T 1,0, CFG w 2 `mu_tb`,
     K1, seed theo câu, khử rè 0,02), so với `ct_abc_step=019999` theo cặp câu: CER không tăng quá 0,5 điểm, SECS ECAPA với
     audio mẫu không giảm quá 0,01. Đạt thì nghe mù A/B 10 cặp zero-shot; không thua nhiều hơn thắng thì `ct_moi` phục vụ
     cả hai chế độ. Không đạt thì app nạp hai checkpoint: `ct_moi` cho chọn giọng, `ct_abc` cho zero-shot._
  3. _Mel GTA cho vocoder (Phần 2) sinh từ mốc đã chọn._
- _Kết quả chọn mốc (19/12/2026, `do_final/bao_cao_ct_moi.md`): luật 1 chọn **30k** (`ct_moi_step=029999.ckpt`). Chỉ 30k và
  35k có độ dài đạt, CER cùng 0,84 %, nên lấy mốc sớm hơn. Rào zero-shot đạt: so với `ct_abc` 20k, SECS ECAPA +0,023
  [0,016; 0,029], CER −0,25 điểm [−0,55; 0,03]. Còn nghe mù A/B 10 cặp zero-shot._
- _Audio mẫu chính thức của 12 giọng (nhóm nghe chốt 19/12/2026): giữ câu train giống tâm giọng nhất, riêng Chi Nguyễn đổi
  sang `d48531051f502635279771c6` (câu train 7,3 s)._
- _Vocoder Phần 2 (viết trước khi đo, nhóm duyệt 19/12/2026). Lệnh: `matcha_prep/THUE_MAY.md` mục 20, Phần 2._
  1. _Mel GTA từ `ct_moi` 30k như mục 3.6: T 0,3, 10 bước, ID + audio mẫu chính thức, độ dài từng âm theo MAS trên audio
     thật. Dữ liệu: 12 giọng, 8 810 câu train (`du_an.txt`, 16,6 giờ) và 399 câu val; không dùng PhoAudiobook._
  2. _Khởi tạo từ HiFi-GAN universal (bộ sinh `hifigan_univ_v1`, bộ phân biệt `do_02500000`), tham số như mục 3.6. Dừng ở
     60 000 bước, lưu mỗi 5 000 bước._
  3. _Đo: mel suy luận của 399 câu val sinh một lần như web (T 0,3, K1), rồi qua universal + 0,02, universal + 0,00025, ft050k
     (chỉ tham chiếu: học 5 giọng cũ), bản mới 20k / 40k / 60k. Chỉ số của `do_de_cuong.py`._
  4. _Chọn mốc: trong các mốc có CER không cao hơn universal + 0,00025 quá 0,5 điểm, lấy SECS cao nhất; các mốc kém nhau dưới
     0,01 thì lấy mốc sớm nhất. Đổi so với mục 3.6 (UTMOS) vì lần 19/11 UTMOS ngược với nghe mù._
  5. _Nghe mù A/B 24 cặp (2 câu mỗi giọng): mốc đã chọn, không khử rè, so với universal + 0,02. Lên web khi thắng nhiều hơn
     thua và không bị đánh dấu rè nhiều hơn. Bản mới bị đánh dấu rè từ 8/24 cặp trở lên thì nghe thêm bản mới + khử rè 0,005._
  6. _Zero-shot giữ universal + 0,02._
- Kết quả đo (20/12/2026, RTX 3090, 399 câu val, `do_vocoder_c12/de_cuong/bao_cao.md`): universal + 0,00025 CER 0,80 %,
  SECS 0,717; universal + 0,02 (web) CER 0,93 %, SECS 0,708; ft050k CER 1,49 %, SECS 0,665; bản mới 20k / 40k / 60k CER
  1,01 / 1,07 / 0,93 %, SECS 0,781 / 0,779 / 0,787. Cả ba mốc mới qua ngưỡng CER (≤ 1,30 %); 20k và 40k kém 60k dưới 0,01 SECS,
  nên luật 4 chọn **20k** (`runs/hifigan_c12/g_00020000`). Nghe mù A/B 24 cặp (luật 5): `do_vocoder_c12/nghe_ft020k_idaudio/`.

### 4.1. Định nghĩa style

**Style (phong cách) là nhóm giọng mà người dùng chọn.** Có hai loại, nằm chung một danh sách:

| Loại | Style | Giá trị cột `phong_cach` |
|---|---|---|
| Cách đọc | Truyện và sách nói, tin tức, podcast | `Audiobook`, `News`, `Podcast` (đã có) |
| Địa phương (phần phụ) | 1–2 tỉnh, chọn theo nguồn tìm được | Giá trị mới, ví dụ `NgheAn` |

Mã hiện tại đã dùng cột này: `danh_gia.py` tự lập bảng theo `phong_cach`, `app.py` nhóm giọng theo cột này và chỉ cần thêm tên
hiển thị vào `DOMAIN_LABEL`.

Hai lưu ý:

- Một giọng Nghệ An đọc truyện thuộc style `NgheAn`. `speakers.tsv` vẫn ghi riêng `vung_mien`, `cach_doc`, `gioi_tinh`, vì RQ2 và RQ3
  phải tách các yếu tố này khi phân tích. Người dùng chỉ thấy một danh sách style.
- Hệ thống đọc đúng văn bản được nhập. Nó đọc được từ địa phương như mô, tê, răng, rứa nếu người dùng gõ và giọng đó đã học các
  từ này, nên kịch bản thu cần có các từ đó. Nó không tự chuyển văn bản phổ thông sang từ địa phương.

### 4.2. Phạm vi giọng địa phương

Chốt ngày 3/11/2026: phần chính là các style cách đọc. Giọng địa phương là phần phụ, chỉ cần 1–2 giọng để demo.

- Mỗi giọng là **một người**, ít nhất khoảng 1 giờ, một bộ thu. Trong mô hình nó là một giọng mục tiêu bình thường với một ID,
  không cần thiết kế riêng.
- Nguồn: một kênh internet có xin phép chủ kênh, hoặc tự thu. Dò kênh tối đa 1 tuần, không có thì tự thu.
- Không dùng ViMD làm giọng chọn được: mỗi người chỉ khoảng 28 giây và là phỏng vấn truyền hình. Không gộp nhiều người vào
  một ID, vì giọng sinh ra có thể không ổn định giữa các câu. ViMD chỉ có thể dùng để luyện nhánh audio mẫu (mục 6.2).
- Thử thêm, chưa kiểm chứng: đưa audio mẫu giọng địa phương vào chế độ audio mẫu. Âm sắc và ngữ điệu có thể theo được; phát âm
  và thanh địa phương thì không chắc, vì đầu vào vẫn là IPA giọng Bắc.
- Giọng không đạt thì demo không có giọng địa phương. Phần chính không bị ảnh hưởng.

### 4.3. Nguồn

| Nguồn | Có gì | Dùng vào việc gì | Giới hạn |
|---|---|---|---|
| Tự thu | Đúng vùng, có kịch bản, có đồng ý | Giọng địa phương; cùng người đọc hai kiểu cho RQ3 | Cần tổ chức |
| PhoAudiobook | 735 người đọc, 167 GB; phần train 940 giờ, 710 người | Huấn luyện trước toàn bộ, có ID (mục 6.2); val 5 người và PAB-U 20 người chưa gặp để đánh giá zero-shot | Không có nhãn vùng; chỉ nghiên cứu, giáo dục; không phát hành lại |
| ViMD | 63 tỉnh, 102,56 giờ, 12 955 người, nhãn tỉnh và giới tính | Tùy chọn: luyện nhánh audio mẫu, ID rỗng (mục 6.2) | Mỗi người tối đa 3 phút, phỏng vấn truyền hình; không làm giọng được; không ghi license cụ thể |
| viVoice | 1 017 giờ, 186 kênh YouTube, 24 kHz | Chưa dùng; chỉ khi thiếu người nói cho nhánh audio mẫu | Cần email trường để xin quyền; CC-BY-NC-SA |
| VNSpeechCorpus (2004) | 100 giờ giọng đọc, có Nghệ An, Hà Tĩnh | Rất hợp nếu xin được | Chưa xác minh còn tải được không |
| YouTube | Sách nói, tin tức, podcast; vài kênh giọng địa phương | Nguồn chính cho các style cách đọc | Phải thẩm định, chỉ dùng nghiên cứu |

Ứng viên giọng địa phương trên YouTube (mới đọc metadata, chưa xác nhận giọng): "Mèo mun kể chuyện bằng tiếng Nghệ An" (5 video, khoảng
144 phút); clip Kiệt Hà Tĩnh (chủ yếu bản đăng lại, dễ lẫn nhạc); kênh "Giọng Huế" (khoảng 34 phút); podcast của Báo và Phát
thanh, Truyền hình Huế. Kênh ít khi ghi rõ giọng, nên tìm theo người nói hiệu quả hơn tìm từ khóa "giọng X". Các dạng độc
thoại dài như bài giảng, lớp học trực tuyến cũng đáng thử.

Tỉ lệ giữ lại từ audio gốc tới train của dự án: sách nói khoảng 45–70 %, tin tức khoảng 50 %, podcast có khách khoảng 10 %.

### 4.4. Quy trình tự thu

Tự thu giải quyết ba việc: có văn bản đúng nên không phụ thuộc ASR; có đồng ý nên dùng được cho demo; và cho phép so sánh
sạch vì cùng micro, cùng phòng, cùng kịch bản.

**Người đọc (2–3 người):**

| Ai | Số người | Đọc gì |
|---|---|---|
| Người địa phương | 1–2, nếu không lấy được từ kênh internet | Khoảng 1 giờ, một kiểu đọc |
| Người đọc cả hai kiểu | 1, có thể trùng người trên | Khoảng 30 phút tin tức và 30 phút truyện, cho RQ3 |

**Kịch bản:**

- Khoảng 360 đoạn, mỗi đoạn 5–15 s, đúng cỡ mẫu huấn luyện, tương đương khoảng 1 giờ tiếng nói.
- Người đọc hai kiểu: một nửa tin tức, một nửa truyện. Người địa phương đọc một kiểu.
- Chọn tham lam từ transcript của dự án để phủ đủ thanh, phụ âm đầu, vần.
- 20 đoạn chung cho mọi người làm tập test, không đưa vào train.
- Khoảng 10 đoạn chứa từ địa phương cho riêng người vùng đó.

**Thu âm:**

- Một micro, một phòng yên tĩnh, cùng khoảng cách, WAV 44,1 kHz trở lên, không xử lý hậu kỳ.
- Mỗi đoạn một file, tránh phải căn chỉnh. Mỗi buổi tối đa 1 giờ.
- Ước lượng 2–3 giờ thu cho 1 giờ tiếng nói.
- Thu trước kỳ thi cuối kỳ.

**Đồng ý:** văn bản ký ghi rõ mục đích, phạm vi dùng (khóa luận, demo), cách lưu, quyền rút lại.

**ID giọng:** "một ID = một người + một bộ thu" vẫn giữ, cấp từ 9 trở lên (7 và 8 dành cho tách bộ thu ở P3, mục 3.7;
_sửa 26/11/2026_). Người đọc hai kiểu có 2 ID, một cho tin tức, một
cho truyện. Đây là cách sạch nhất để trả lời RQ3: cùng người, cùng micro, khác cách đọc.

**Mã nguồn:** `pho_chuan_bi.py` đang cần `data/Processed/<phong_cach>/<ten>/clips.csv`, nên dữ liệu tự thu cần script riêng
`build_tu_thu.py`: ghép kịch bản với file, chuẩn −20 LUFS, IPA, filelist. Không lọc bằng hai ASR; ASR chỉ dùng để phát hiện
đoạn đọc sai.

### 4.5. Việc riêng cho giọng địa phương

- **Transcript.** ASR sai nhiều hơn với giọng địa phương (ViMD: WER miền Trung 17,15 %, Bắc 12,17 %, Nam 13,54 %), nên ngưỡng
  CER ≤ 0,10 sẽ loại đúng các đoạn đậm nhất. Giọng lấy từ internet thì sửa transcript tay, giữ nguyên từ địa phương. Giọng tự
  thu thì dùng kịch bản.
- **Đầu vào.** Giữ espeak-ng `vi` cho mọi giọng. Các biến thể `vi-vn-x-central`, `vi-vn-x-south` chỉ đổi phụ âm, ký hiệu thanh
  giữ nguyên, và không có biến thể Nghệ An hay Phú Yên. Mô hình phải học cách phát âm của vùng từ chính dữ liệu của giọng đó.

### 4.6. Các style cách đọc (phần chính)

- Tách hai bộ thu của `manh_tuan` và `hong_nhung` thành ID riêng (`bo_thu.tsv` đã có).
- Hiện Audiobook có 3 giọng, News có 2 giọng cùng một kênh, Podcast có 1 giọng. Thêm ít nhất 1 giọng podcast và 1 giọng tin
  tức từ kênh khác. Giữ riêng một giọng mới, không đưa vào huấn luyện trước và tinh chỉnh chung, làm giọng thử cho RQ4b.
- Thêm cột `gioi_tinh`, `vung_mien`, `cach_doc` vào `speakers.tsv`.

Mục tiêu của dữ liệu dự án:

| Phần | Hiện có | Cần thêm | Tải về khoảng |
|---|---|---|---|
| Audiobook | anh_khoi, hong_nhung, manh_tuan (hai giọng sau có 2 bộ thu) | Xét `kim_ngan` (đã có trong `data/Raw`, chưa dùng); tách bộ thu | Không cần tải |
| News | news_01, news_02, cùng một kênh | Ít nhất 1 giọng từ kênh khác, ít nhất 1 giờ sau lọc | 3–4 giờ mỗi giọng |
| Podcast | thuyminh (0,84 giờ train, có khách) | Ít nhất 1 giọng podcast một người nói; thêm dữ liệu thuyminh nếu có | 3–4 giờ mỗi giọng |
| Giọng giữ riêng (RQ4b) | Chưa có | 1 giọng mới, ít nhất khoảng 70 phút sau lọc (60 phút tinh chỉnh và câu test), không đưa vào train | 3–4 giờ |
| Địa phương (phần phụ) | Chưa có | 1–2 giọng, khoảng 1 giờ mỗi giọng (mục 4.2) | Tùy nguồn |
| Đọc hai kiểu (RQ3) | Chưa có | 1 người tự thu: 30 phút tin tức và 30 phút truyện | Tự thu |

### 4.7. Tìm và thẩm định nguồn internet

Chất lượng nguồn không sửa được bằng mô hình, nên thẩm định trước khi tải. Nếu một style không tìm được nguồn sạch thì bỏ style
đó: ít style rõ ràng tốt hơn nhiều style nhòe.

| Style | Từ khóa | Cạm bẫy | Nên tìm |
|---|---|---|---|
| Truyện, sách nói | truyện đêm khuya, sách nói, đọc truyện, audiobook tiếng việt, truyện ngắn, tiểu thuyết | Nhạc nền gần như suốt; tách nhạc để lại artefact. Nhiều kênh đổi người đọc giữa các tập | Kênh đọc không nhạc, truyện của đài phát thanh, playlist cùng một người. Nghe tập đầu, giữa, cuối |
| Tin tức | bản tin, điểm tin, đọc báo, thời sự, tin nhanh, podcast tin tức | Phóng sự, phỏng vấn, nhiều người dẫn luân phiên, nhạc hiệu | Kênh một người đọc liên tục, podcast tin tức, bản tin radio |
| Podcast | podcast, tâm sự, chia sẻ, một mình, độc thoại, vlog | Đa số là phỏng vấn nhiều người | Podcast một người nói suốt tập, vlog nói một mình |
| Tránh hẳn | thuyết minh phim | Tiếng phim gốc, kể cả thoại, nằm bên dưới; không tách được | |

**Trước khi tải.** Xem quy mô playlist mà không tải audio, rồi thẩm định chất lượng:

```bash
yt-dlp --flat-playlist -J "URL" | python -c "
import json,sys
d=json.load(sys.stdin); e=d.get('entries',[d])
h=sum((x.get('duration') or 0) for x in e)/3600
print(f'{len(e)} video, {h:.1f} giờ, TB {h*60/max(len(e),1):.0f} phút/video')
"
python pipeline/p0_audition.py --url "URL" --samples 3
```

`p0_audition.py` trả NHẬN / CÂN NHẮC / LOẠI theo ngưỡng `TH` trong mã:

| Chỉ số | Ngưỡng | Sửa được không |
|---|---|---|
| Băng tần hữu dụng | tốt ≥ 9 kHz; dưới 7,5 kHz → LOẠI | Không: thông tin đã mất khi nén |
| Sàn nhiễu | tốt ≤ −50 dB; trên −38 dB là có nền | Xem hai dòng dưới |
| Sàn nhiễu cao, âm sắc > 0,55 | Nhạc nền | Được, bằng Demucs |
| Sàn nhiễu cao, âm sắc ≤ 0,55 | Nhiễu phòng, hiss → LOẠI | Không |
| Biến thiên mức thoại | < 2,5 dB → LOẠI; < 5 dB → cảnh báo | Không: nén động đã san phẳng nhịp |
| Dải động | cảnh báo khi < 22 dB | Hạn chế |
| Clipping | > 1 % → LOẠI; > 0,1 % → cảnh báo | Không |
| Tỉ lệ khoảng lặng | ngoài 5–55 % → cảnh báo | Một phần |

Sau đó vẫn phải nghe khoảng 90 giây mỗi nguồn (mẫu ở `audition_samples/`). Máy không phát hiện được người đọc đổi giữa các
tập, giọng gượng, đọc sai nhiều, lẫn phương ngữ.

**File đã tải.** `audiobook_scan.py` quét toàn bộ thời lượng: nhạc hiệu đầu và cuối (so khớp dạng sóng giữa các file cùng bộ,
và chỉ số điều biến 2–8 Hz), khối 30 s có nhạc nền hoặc nhiễu, khối F0 lệch quá 4 MAD (nghi đổi người đọc hoặc đóng vai), độ
to từng khối.

```bash
python matcha_prep/audiobook_scan.py --selftest        # chạy sau mỗi lần sửa mã
python matcha_prep/audiobook_scan.py --dir data/Raw/Audiobook --out reports/audiobook
```

Công cụ phân tích ở 44,1 kHz; giải mã ở 22,05 kHz thì mọi nguồn đều hiện băng tần 10,9 kHz. F0 lệch chỉ là dấu hiệu. Nghe
các đoạn trong `nghe/` trước khi dùng `trim.tsv`. Lời giới thiệu do chính người đọc nói thì công cụ không bắt được, phải lọc
theo transcript.

**Chạy thử khoảng 1 giờ mỗi giọng** qua quy trình `THUE_MAY.md` mục 3 trước khi xử lý toàn bộ, rồi trả lời: tỉ lệ giữ lại
bao nhiêu; transcript có đúng không (nghe 30 đoạn, không được bỏ qua vì văn bản lệch audio làm mô hình học rác trong khi loss
vẫn giảm); văn bản chuẩn hóa có sạch không; phân bố độ dài; cần tải bao nhiêu giờ thô cho chỉ tiêu của giọng.

**Bảng theo dõi nguồn**, điền ngay khi thẩm định, đưa vào phụ lục báo cáo: ID giọng, style, kênh, URL, giờ thô, kết luận p0,
băng tần, sàn nhiễu, âm sắc, nghe thử, giờ sau lọc, ghi chú. ID dùng chung với `matcha_prep/speakers.tsv`.

| Hiện tượng | Nguyên nhân thường gặp | Xử lý |
|---|---|---|
| Lọc loại phần lớn dữ liệu | Nhiều người nói, hoặc CER cao do nhạc nền | Xem lý do loại trong báo cáo dựng dữ liệu |
| Một giọng nghe kém hẳn | Ít dữ liệu, hoặc trộn nhiều bộ thu | Một ID là một người, một bộ thu |
| Train lâu vẫn đọc không rõ | Bảng ký hiệu lệch, metadata lệch, hoặc mẫu quá dài | Ba nguyên nhân này chiếm gần như mọi trường hợp |

### 4.8. Cấu trúc thư mục và sổ nguồn

Không thêm gì vào `data/Raw`: đó là nguồn của v2 và v2b, giữ nguyên để tái lập. Giọng mới đi theo cấu trúc sau (đã tạo
5/11/2026):

```text
data/
├── Raw/            giữ nguyên (gồm cả kim_ngan chưa dùng)
├── Goc_v3/         file tải về, chưa xử lý: <Style>/<giong>/<bo_thu>/<giong>_<bo_thu>_001.<đuôi gốc>
├── Raw_v3/         sau Demucs, cùng đường dẫn, đuôi .wav
└── Tu_thu/         kich_ban/, dong_y/ (không đưa lên máy thuê), <Style>/tt_01/wavs/

config/nguon_v3.tsv       sổ nguồn, mỗi file một dòng
config/mau_giong_v3.tsv   3–5 đoạn chắc chắn là người đó cho mỗi bộ thu, làm mẫu giọng cho ECAPA
```

| Cấp | Ý nghĩa | Giá trị |
|---|---|---|
| `<Style>` | Trùng cột `phong_cach` trong `speakers.tsv` | `Audiobook`, `News`, `Podcast`, tỉnh địa phương như `NgheAn` |
| `<giong>` | Một người nói | Tên không dấu; người tự thu dùng mã `tt_01`, `tt_02` |
| `<bo_thu>` | Một kênh hoặc một điều kiện thu | Tên kênh hoặc tên bộ sách, không dấu |

Quy tắc:

1. Tên file không dấu, không khoảng trắng, không trùng trên toàn bộ dữ liệu (`pho_chuan_bi.py` dừng nếu trùng).
2. Khác người là khác thư mục `<giong>`; khác kênh là khác thư mục `<bo_thu>`. Mỗi bộ thu tách riêng ngay từ đầu.
3. File có nhiều người cần lấy thì đặt vào `<Style>/_chung/<kenh>/` và ghi các giọng trong sổ.
4. Không tạo `data/raw`: Windows không phân biệt hoa thường, nên đó chính là `data/Raw`.
5. File hỏng hoặc sai người thì không xóa: đổi `trang_thai` thành `loai` và ghi lý do.

Sổ `nguon_v3.tsv` có các cột `file`, `giong`, `style`, `bo_thu`, `url`, `gio`, `gioi_tinh`, `vung_mien`, `cach_doc`, `vai_tro`
(`train` hoặc `giu_rieng`), `trang_thai` (`moi`, `nghe_ok`, `demucs`, `loai`), `ghi_chu`. Sổ `mau_giong_v3.tsv` có `giong`,
`bo_thu`, `file`, `bat_dau_s`, `ket_thuc_s`, `ghi_chu`: ghi lúc nghe thẩm định, mỗi đoạn 3–10 s chỉ có đúng người đó nói.

Quy trình cho mỗi nguồn:

1. Thẩm định bằng `p0_audition.py` rồi tự nghe khoảng 90 giây (mục 4.7).
2. Tải vào `Goc_v3`, giữ định dạng gốc:
   `yt-dlp -f bestaudio -o "data/Goc_v3/<Style>/<giong>/<bo_thu>/<giong>_<bo_thu>_%(autonumber)03d.%(ext)s" "URL"`.
   Tải thêm đợt sau thì dùng `--autonumber-start <số tiếp theo>`.
3. Ghi sổ nguồn; nghe và ghi 3–5 đoạn mẫu giọng.
4. Chạy Demucs, xuất sang `Raw_v3` theo đúng đường dẫn.

Các bước dùng GPU (Whisper-large-v3, gán giọng ECAPA, PhoWhisper) chạy chung đợt thuê máy với dữ liệu PhoAudiobook, nên audio
của mọi giọng mới cần nằm trong `Raw_v3` trước đợt thuê. `pho_chuan_bi.py` hiện lấy ánh xạ giọng và clip mẫu từ
`data/Processed`; cần sửa để đọc hai sổ trên.

---

## 5. Đánh giá

### 5.1. Nguyên tắc

- **Val dùng để chọn, test chỉ dùng để báo cáo.** Mọi quyết định về A, B, C và tham số sinh đều lấy trên val dự án (200 câu của 5 giọng từ 11/11/2026).
- Với chế độ audio mẫu: chọn checkpoint và tham số trên val PhoAudiobook (5 người chưa gặp); PAB-U (20 người chưa gặp) chỉ
  dùng để báo cáo.
- Tiêu chí đặt trước khi chạy. Mỗi thí nghiệm chỉ đổi một thứ. Ghi md5 filelist, config, seed.
- Tập test cố định: 120 câu `test_sach` (md5 `88c7dcdc…`), văn bản kiểm tay thành `test_sach_v3`. Đo bằng PhoWhisper-medium,
  khác ASR dùng tạo nhãn. Câu test không bao giờ vào train: loại theo nội dung và theo thời gian trong file gốc.
- Mọi bảng đều kèm audio thật và mel thật qua vocoder. Với giọng đọc địa phương, dùng CER sinh trừ CER thật, vì ASR cũng sai
  nhiều trên audio thật.

### 5.2. Chỉ số

| Nhóm | Chỉ số | Trạng thái |
|---|---|---|
| Độ dễ hiểu | CER, SER | Có |
| Giống giọng | SECS tâm, nhận dạng giọng | Có |
| Giống giọng | SECS-WavLM theo giao thức VALL-E và P-Flow: cosine giữa embedding WavLM-TDNN của câu sinh và của audio mẫu | Cần viết |
| Nhịp | Độ dài, khoảng ngừng | Có |
| Nhịp | Phân bố khoảng ngừng (Wasserstein), nPVI | Cần thêm |
| Tốc độ | RTF trên V100 | Có |
| Tốc độ | RTF trên CPU | Cần đo |
| Thanh điệu | Xem 5.3 | Cần viết |
| Vùng miền | Người cùng quê chấm, chỉ cho 1–2 giọng địa phương | Cần làm |
| Tự nhiên | UTMOS (mô hình học trên tiếng Anh, chỉ so tương đối, báo tương quan với MOS) | Có mã, chưa chạy |
| Chủ quan | MOS, CMOS, SMOS (độ giống giọng) | Chưa có |

### 5.3. Thí nghiệm theo câu hỏi

**RQ1:** mục 3.

**RQ2, thanh điệu.** Làm tăng dần.

1. Bản cơ bản: đối chiếu thanh IPA với dấu chữ viết để loại lỗi frontend, rồi đo tỉ lệ âm tiết sai thanh qua ASR so với audio
   thật, theo giọng và loại thanh. Cách đo: nhận dạng bằng PhoWhisper, dóng âm tiết với văn bản sau khi bỏ dấu thanh, đếm âm
   tiết khớp phần gốc nhưng sai thanh. Trong IPA, ký hiệu thanh nằm trong âm tiết và thanh ngang không có ký hiệu, ví dụ
   `ɗˌaː5 t͡ʃˈəː4 tˈe-2ɲ kwˈaːɜn`.
2. Bản đầy đủ: câu khó đoán nghĩa (SUS) để ASR không dựa vào ngữ cảnh, kèm khoảng 50 câu do nhóm tự đọc làm mức sai của chính
   ASR; thêm bộ phân loại thanh học trên audio thật. Đặc trưng: log-F0 chuẩn hóa lấy vài điểm trong âm tiết, độ dài, năng
   lượng; kiểm định loại trừ theo giọng; ranh giới âm tiết lấy từ độ dài mô hình sinh; báo độ chính xác trên audio thật làm
   trần. Nếu ASR và bộ phân loại mâu thuẫn thì ưu tiên bộ phân loại, vì mô hình ngôn ngữ trong ASR sửa thanh theo ngữ cảnh.
   Phân tích ở mức âm tiết, theo vị trí trong ngữ đoạn.
3. Bản ấn tượng: vẽ đường cao độ theo từng thanh cho giọng địa phương và một giọng Bắc, audio thật so với audio sinh. Theo bảng trên Wikipedia, sắc ở
   Bắc là 35 nhưng ở Vinh là 11, nên cùng ký hiệu thanh có thể cho đường cao độ rất khác. Cần đối chiếu với Honda (2006) và
   Nguyễn Văn Lợi (2002) trước khi viết vào báo cáo.

Lưu ý: miền Nam gộp hỏi và ngã, nên đọc giống nhau không phải lỗi. Thanh nặng và ngã có thanh quản hóa, bộ dò F0 hay hỏng.

**RQ3, phong cách và kênh thu.**

- Hoán đổi nhịp: chạy encoder hai lần cho cùng câu, lấy `mu_x` của giọng A, `logw` của giọng B, rồi giải mã bằng giọng A. Được
  âm sắc và kênh của A, nhịp của B. Chỉ cần sửa mã sinh, không train lại.
- Xem bộ phân loại phong cách và người nghe nhận theo A hay theo B. Làm thêm bản chuẩn hóa tổng độ dài để tách tốc độ khỏi kiểu
  ngắt nghỉ.
- Đối chứng kênh: so hai bộ thu của cùng một người (`manh_tuan`, `hong_nhung`) với khác biệt giữa các nhóm.
- Kiểm chứng mạnh nhất: cùng người tự thu, đọc tin và đọc truyện.
- Phong cách theo audio mẫu: cùng một ID, audio mẫu lấy từ đoạn đọc tin và đoạn đọc truyện của cùng người tự thu. Đo đầu ra
  đổi kiểu đọc theo audio mẫu tới mức nào (nhịp, khoảng ngừng, bộ phân loại phong cách, người nghe).

**RQ4, hai chế độ.**

- (a) Giọng đã học: 5 giọng dự án trên tập test (120 câu, bỏ phần của thuyminh), và 20 người PAB-S. So ba cách đưa giọng vào trên cùng trọng số: chỉ ID,
  chỉ audio mẫu, ID + audio mẫu. Audio mẫu lấy từ một câu khác của cùng người; thử vài audio mẫu khác nhau để đo độ ổn định.
  Đo SECS tâm, SECS-WavLM, CER, nhịp, khoảng ngừng, theo từng style.
- (b) Giọng mới: giọng giữ riêng ở mục 4.6. Zero-shot từ 3 s audio mẫu, so với tinh chỉnh ID bằng 5/15/30/60 phút. Kết quả là
  điểm hòa vốn: cần bao nhiêu phút thì tinh chỉnh vượt zero-shot. Đo thêm mức suy giảm của giọng cũ sau khi tinh chỉnh. ID mới
  khởi tạo từ tâm nhóm.
- Tùy chọn, khoảng 12 giờ V100: mô hình chỉ có bảng tra, cùng dữ liệu, 50 000 bước. So với checkpoint 50 000 bước của mô hình
  lai ở chế độ chỉ ID, để trả lời câu "thêm nhánh audio mẫu có làm chế độ chọn giọng kém đi không".
- Bỏ so sánh huấn luyện chung với huấn luyện riêng từng giọng (khoảng 10 giờ V100): ít liên quan tới hai chế độ, chỉ làm nếu
  còn dư GPU.

**RQ5, dữ liệu.** Độ chính xác gán giọng trên mẫu đã nghe tay; CER transcript trên 120 câu đã kiểm; phân bố khoảng ngừng của dữ
liệu cuối so với audio gốc; v1 so với v2.

**So sánh với hệ thống khác.** Chạy viXTTS (công khai) và, nếu xin được quyền, F5-TTS tiếng Việt trên PAB-U và 120 câu test,
cùng audio mẫu 3 s, cùng chỉ số, kể cả tỉ lệ sai thanh và RTF trên CPU. F5-TTS cần văn bản của audio mẫu: dùng văn bản đúng.
Bài PhoAudiobook [3] báo WER trên PAB-U: XTTS-v2 4,31 %, VALL-E 12,90 %, VoiceCraft 15,14 %, audio thật 0,83 %. Trên câu ngắn
của VIVOS, XTTS-v2 lên 37,81 % vì sinh thừa ở cuối câu. Các số này chỉ để tham chiếu vì khác ASR đo. Nếu đủ thời gian, thêm
VIVOS để đo câu ngắn.

### 5.4. Ngưỡng đạt của mô hình cuối (đề xuất, chốt với thầy trước khi đo)

| Chỉ số | Hiện tại (v2b, val) | Ngưỡng |
|---|---|---|
| Độ dài sinh/thật | 0,81 | 0,95–1,05, không dùng hệ số riêng từng giọng |
| Số khoảng ngừng sinh/thật | 0,77 | ≥ 0,90 |
| CER sinh trừ CER thật | 1,8 điểm | ≤ 1,0 điểm |
| SECS tâm trung bình | 0,773 | ≥ 0,80 |
| SECS tâm thấp nhất | 0,671 | ≥ 0,72 |
| Nhận dạng đúng giọng | 100 % với 6 giọng | ≥ 95 % với số giọng cuối |
| RTF trên CPU | Chưa có | < 1 |
| CER chế độ audio mẫu trên PAB-U | Chưa có | ≤ CER của viXTTS trên cùng tập, cùng audio mẫu |
| SECS-WavLM chế độ audio mẫu | Chưa có | Báo cáo cùng viXTTS; không đặt ngưỡng |

### 5.5. Khảo sát nghe

- Ít nhất 15–20 người, mỗi người khoảng 15 phút, thứ tự ngẫu nhiên, có audio thật làm mốc.
- Làm ngay trên web app. MOS cho so sánh hệ thống, CMOS hoặc AB cho so sánh độ dài.
- Với giọng địa phương: thêm người cùng quê chấm "có đúng giọng không".
- Thêm vài câu hoán đổi nhịp, hỏi người nghe đây là giọng đọc tin hay đọc truyện.
- Với chế độ audio mẫu: SMOS (giống giọng so với audio thật của người đó), và bài AB giữa chọn giọng và audio mẫu trên cùng câu.

---

## 6. Mô hình nền lai và mô hình cuối

Chốt ngày 5/11/2026: huấn luyện trước một mô hình lai, có cả bảng tra ID lẫn nhánh audio mẫu, trên toàn bộ PhoAudiobook. Mô
hình phục vụ hai chế độ và là điểm khởi tạo của mọi lần tinh chỉnh.

### 6.1. Thiết kế

Cách làm theo P-Flow [28]. P-Flow cùng dòng với Matcha (text encoder kiểu Glow-TTS, MAS, prior loss, bộ độ dài tách gradient,
decoder flow matching) và dùng đúng cấu hình âm thanh của dự án (22 kHz, 80 mel, hop 256, HiFi-GAN universal, IPA qua
phonemizer). Trên LibriTTS (2 456 người; dùng 256 giờ câu dài hơn 3 s), P-Flow đạt SECS 0,544 trên người chưa gặp (audio thật
qua HiFi-GAN: 0,64), gần VALL-E (0,580) train trên 60 000 giờ. Thay audio mẫu bằng một vector giọng cố định thì SECS chỉ còn
0,373; YourTTS, cũng dùng vector cố định, đạt 0,337. Vì vậy không dùng vector ECAPA.

**Khi train:**

1. Mỗi câu (5–15 s) được cắt ngẫu nhiên một đoạn 3 s (259 khung mel) **trong chính câu đó** làm audio mẫu.
2. Audio mẫu đi qua một lớp chiếu 80 → 192 và prenet, cộng một embedding học được để phân biệt với âm vị, rồi đặt **trước**
   chuỗi âm vị trong cùng transformer của text encoder. Attention cho mỗi âm vị nhìn được audio mẫu. Sau transformer chỉ giữ
   phần âm vị để ra `mu` và độ dài, nên MAS, bộ độ dài và decoder giữ nguyên cách chạy.
3. Embedding ID 64 chiều vẫn ghép vào encoder và decoder như Matcha hiện tại.
4. **Không tính loss trên đoạn 3 s đã làm audio mẫu**, ở cả prior loss lẫn loss của decoder. P-Flow cho thấy thiếu bước này
   thì mô hình chỉ học chép lại audio mẫu.
5. Bỏ ngẫu nhiên, độc lập theo từng mẫu: ID với xác suất 0,5 (thay bằng ID rỗng), audio mẫu với xác suất 0,2 (che khỏi
   attention), `mu` với xác suất 0,1 (cho CFG). Kết quả: khoảng 40 % mẫu có cả hai, 40 % chỉ audio mẫu, 10 % chỉ ID, 10 % không
   có thông tin giọng. Đây là tỉ lệ xuất phát, kiểm lại ở lần chạy thử.
6. Dữ liệu không có ID đáng tin, ví dụ ViMD, luôn dùng ID rỗng.

**Khi sinh:**

| Chế độ | Đưa vào | Dùng cho |
|---|---|---|
| Chọn giọng | ID + một audio mẫu cố định của giọng đó (cột mới `audio_mau` trong `speakers.tsv`) | Luồng style → giọng |
| Chỉ ID | ID, không audio mẫu | Đối chứng trong RQ4 |
| Audio mẫu (zero-shot) | 3 s audio của người bất kỳ, ID rỗng | Giọng mới, tab tải audio |

Audio mẫu khi sinh là 3 s có tiếng nói (bỏ lặng đầu cuối), lấy từ một câu khác, tính mel và chuẩn hóa bằng đúng mel stats
của dự án. Không cần văn bản của audio mẫu.

**Những thứ cố định từ đây** (đổi sau này là phải huấn luyện trước lại):

| Hạng mục | Chốt |
|---|---|
| Đầu vào | IPA espeak 1.52 `vi`, 229 ký hiệu, `n_vocab` 256, chèn blank, giữ dấu câu |
| Âm thanh | 22 050 Hz, 80 mel, hop 256, 0–8 kHz, HiFi-GAN, mel stats −5,662742 / 2,477376 |
| ID | Bảng 64 chiều, `n_spks` 1024: 0–99 dự án, 100–809 PhoAudiobook, 1023 là ID rỗng |
| Audio mẫu | 3 s, cắt trong cùng câu khi train, đặt trước âm vị trong text encoder, không tính loss trên đoạn đó |
| Bỏ ngẫu nhiên | ID 0,5; audio mẫu 0,2; `mu` 0,1 |
| Kích thước mạng | Mặc định của Matcha |
| Không làm | Vector giọng cố định (ECAPA) |

### 6.2. Dữ liệu huấn luyện trước

| Nguồn | Lượng | ID | Ghi chú |
|---|---|---|---|
| PhoAudiobook, phần dài | Khoảng 900 giờ, 710 người (mẫu 10–15 s) | 100–809 | Mẫu ghép dài 10–20 s, trung bình 11,66 s, nửa giữa 10,63–12,18 s, nên gần hết lọt cửa sổ. 554 giờ "audio ngắn tăng cường" là chính 940 giờ trên chưa ghép đoạn [3], ngắn hơn 10 s, nên cửa sổ 10–15 s tự loại; khảo sát xác nhận |
| Dữ liệu dự án | Không dùng (chốt 8/11/2026) | — | Mô hình nền chỉ học từ dữ liệu công khai; giọng dự án học ở bước tinh chỉnh |
| ViMD (tùy chọn) | Mẫu 5–15 s sau Demucs | Rỗng | Thêm hàng nghìn người cho nhánh audio mẫu. Quyết sau lần chạy thử |

- Lọc như dữ liệu dự án: câu ảo giác của Whisper, lặp vòng, tốc độ 1,5–8 âm tiết/s, tối đa 2 từ nước ngoài, ký hiệu ngoài
  bảng, trùng 120 câu test (theo 4-gram).
- Chuẩn hóa: 22 050 Hz mono 16-bit, −20 LUFS mỗi người, IPA qua `vi_frontend`.
- Văn bản PhoAudiobook được thêm dấu câu bằng mBART. Khảo sát khoảng 11 file trước khi tải hết: nếu dấu phẩy không khớp chỗ
  ngừng thì bỏ dấu phẩy, chỉ giữ dấu kết câu.
- Tập test của PhoAudiobook (383 câu) gồm PAB-S (20 người đã có trong train) và PAB-U (20 người chưa gặp); tách theo người nói.
- Val để chọn: val PhoAudiobook (5 người chưa gặp, 141 câu) cho chế độ audio mẫu; 200 câu val của người PhoAudiobook đã có
  trong train cho chế độ chọn giọng. PAB-U chỉ dùng khi báo cáo.
- Khảo sát 8/11/2026 (11 file train): WAV 16 kHz mono; hai cụm độ dài tách rõ ở 8–10 s; ước tính 866 giờ trong cửa sổ 10–15 s;
  chỗ ngừng nhiều hơn dấu câu (tỉ lệ 1,5), nên giữ dấu phẩy. Tên người trong test có tiền tố `sachnoi-seen-` hoặc
  `sachnoi-unseen-`, train và val thì không.

### 6.3. Huấn luyện

- Từ đầu, Adam lr 1e-4, batch 32, fp16 trộn như các lần trước. Với card 24 GB: đo đỉnh VRAM ở bước chạy thử 320 mẫu dài
  nhất; tràn thì `data.batch_size=16 trainer.accumulate_grad_batches=2`.
- Trần 200 000 bước, ước tính 35–50 giờ V100. P-Flow train 800 000 bước với batch 64; ngân sách này chỉ bằng khoảng 10–20 %
  của P-Flow, nên không biết trước zero-shot sẽ đạt tới đâu.
- Mỗi 25 000 bước: đo SECS-WavLM và CER trên val PhoAudiobook ở chế độ audio mẫu; CER và SECS tâm trên val dự án ở chế độ
  chọn giọng. Dừng khi SECS không tăng qua hai lần đo liên tiếp. Chạy tiếp được từ `last.ckpt`, không phải train lại.
- Chế độ chọn giọng hội tụ sớm hơn nhiều, nên có thể dùng một checkpoint giữa chừng cho web app và nghe thử trong lúc chờ.
- Đã chạy 8–10/11/2026 trên RTX 3090: 200 000 bước, 30 giờ 39 phút, đo mỗi 5 000 bước ở 5 000–25 000 rồi mỗi 25 000 bước,
  chế độ chọn giọng đo trên val PhoAudiobook thay cho val dự án. Kết quả và checkpoint chọn: Phụ lục C.

### 6.4. Mã nguồn và kiểm thử

| File | Việc |
|---|---|
| `text_encoder.py` | Nhận audio mẫu: chiếu 80 → 192, prenet, embedding phân biệt đoạn, ghép trước âm vị, mask che khi bị bỏ; trả về phần âm vị |
| `matcha_tts.py` | `forward`: cắt audio mẫu ngẫu nhiên từ mel, bỏ ID, audio mẫu và `mu` theo tỉ lệ, mask loss. `synthesise`: ba chế độ sinh |
| `flow_matching.py` | `compute_loss` nhận mask loss riêng, khác mask đầu vào (hiện dùng chung một `mask`) |
| `tools_vi/synth_checkpoints.py`, `tools_vi/app.py` | Thêm audio mẫu vào hàm sinh chép lại (`synthesise_rounded`) |
| `build_pho_nen.py` (mới) | Khảo sát và dựng dữ liệu PhoAudiobook, cấp ID 100–809, ghi `speakers_pho.tsv` |
| `configs/{data,experiment}/pho_nen.yaml` | `n_spks` 1024, các tỉ lệ bỏ, trần bước, val và checkpoint theo lịch đo |
| `danh_gia.py` | SECS-WavLM, đánh giá theo chế độ, tập val PhoAudiobook và PAB-U |
| `QUY_UOC.md` | `n_spks` 1024, dải ID, ID rỗng, quy ước audio mẫu |

Kiểm thử trên CPU trước khi thuê máy:

- Tắt nhánh audio mẫu và mọi tỉ lệ bỏ: kết quả y hệt Matcha gốc với cùng seed.
- Mask loss: tổng mask bằng độ dài câu trừ 259 khung; đổi giá trị mel trong đoạn bị che không làm đổi loss của decoder.
- Audio mẫu bị bỏ: đổi nội dung audio mẫu không làm đổi `mu`.
- Tỉ lệ bỏ đo trên 10 000 lần rút khớp cấu hình.
- Ba chế độ sinh chạy được, đúng kích thước.

Thứ tự viết code, điều kiện xong từng bước, kiểm thử và nhật ký: `matcha_prep/CODE_MO_HINH_LAI.md`.

### 6.5. Chạy thử và các cổng

**Chạy thử nhỏ:** khoảng 20 000 bước trên khoảng 100 giờ, khoảng 5 giờ V100. Thực tế không chạy thử riêng (chốt 8/11/2026):
lr cố định nên 20 000 bước đầu của lần huấn luyện chính là lần chạy thử; Cổng 1 và Cổng 2 đều đạt, xem Phụ lục C.4.
**Cổng 1** đạt khi cả ba điều sau đúng:

1. Alignment thành đường chéo trước bước 5 000.
2. Chế độ chọn giọng nghe hiểu được trên val của người PhoAudiobook đã có trong train.
3. Ở chế độ audio mẫu trên val PhoAudiobook, SECS-WavLM tăng qua các checkpoint, và audio mẫu đúng người cho SECS cao hơn rõ
   (đề xuất ≥ 0,10) so với khi đưa audio mẫu của người khác. Điều này chứng tỏ mô hình thật sự dùng audio mẫu.

Không đạt điều 3: kiểm lại mask loss và tỉ lệ bỏ ID rồi chạy thử lại một lần. Vẫn không đạt thì huấn luyện trước chỉ với ID,
tức phương án không zero-shot, và báo kết quả âm tính.

**Cổng 2** (sau huấn luyện trước): chọn checkpoint có SECS-WavLM cao nhất trên val PhoAudiobook mà CER không tệ hơn quá 0,5
điểm so với checkpoint có CER tốt nhất.

### 6.6. Tinh chỉnh và mô hình cuối

| Bước | Nội dung |
|---|---|
| Thí nghiệm | Đối chứng, A, B, C, A+B+C tinh chỉnh từ mô hình nền (mục 3.4) |
| Tinh chỉnh cuối | Toàn bộ giọng dự án, giọng mới, giọng địa phương, với các sửa đổi đã qua Cổng 3. Trộn một phần PhoAudiobook để nhánh audio mẫu không quên. So tinh chỉnh toàn mạng với cố định text encoder |
| Đối chứng ngoài | viXTTS, F5-TTS tiếng Việt (mục 5.3) |

### 6.7. GPU

Ước tính khoảng 75–90 giờ V100, chưa tính chạy lại. Dự trù khoảng 100 giờ.

| Việc | Giờ V100 |
|---|---|
| Chạy thử nhỏ | 5 |
| Huấn luyện trước mô hình lai | 35–50 |
| 5 bản A, B, C | 12 |
| Quét CFG và temperature, hai chế độ | 2 |
| C train trên mô hình nền đóng băng | 2 |
| Giọng mới 5/15/30/60 phút (RQ4b) | 5 |
| Đo tập test, chạy viXTTS và F5-TTS | 5 |
| Tinh chỉnh cuối | 3 |
| Tùy chọn: mô hình chỉ bảng tra 50 000 bước | 12 |

---

## 7. Sản phẩm

| Mức | Tính năng |
|---|---|
| Bắt buộc | Nhập văn bản có số và ngày tháng; chọn style; đề xuất giọng; nghe và tải; đọc văn bản dài; `length_scale` đúng cho từng giọng; chế độ audio mẫu: tải 3–10 s audio, hệ thống tự lấy 3 s có tiếng nói |
| Nên có | Tách thanh trượt tốc độ và ngắt nghỉ (nhân độ dài riêng cho token dấu câu); chia văn bản thành đoạn nhiều câu tối đa 15 s để khoảng ngừng giữa câu do mô hình sinh; trang khảo sát nghe; tab so sánh hai chế độ trên cùng câu |
| Ấn tượng | Gợi ý nhóm giọng theo nội dung văn bản; nghe thử nhanh mọi giọng trong nhóm; tự kiểm lỗi bằng ASR và sinh lại câu lỗi; cảnh báo từ lạ kèm từ điển phát âm |

Hạ tầng đề xuất: FastAPI làm backend, giao diện web đơn giản, để đo được độ trễ và số yêu cầu đồng thời. Nếu thiếu thời gian,
giữ Gradio. Chỉ đưa lên công khai các giọng có đồng ý. Giọng lấy từ YouTube dùng tên hiển thị ẩn danh và chỉ dùng trong nghiên
cứu.

**Kịch bản demo khi bảo vệ (khoảng 3 phút):** cùng một câu đọc bằng giọng truyện, tin tức, podcast, rồi một giọng địa phương;
thu 3 s giọng một người trong phòng rồi đọc câu mới bằng giọng đó; nghe so sánh chọn giọng và audio mẫu; cùng một người đọc
tin rồi đọc truyện; bật tắt cải tiến để nghe trước và sau; chạy trên laptop chỉ dùng CPU.

---

## 8. Các giai đoạn

Phân công theo đề cương: **Tài** phụ trách mô hình và thí nghiệm, **Tuyền** phụ trách dữ liệu và đánh giá, hai người cùng làm web
app, nghe kiểm tra và báo cáo. Hai mạch mô hình và dữ liệu chạy song song. Cột GPU ghi việc nào cần máy thuê.

| Giai đoạn | Thời gian | Mục tiêu | Kết thúc bằng |
|---|---|---|---|
| 0. Chốt nền | 2–8/11 | Tập test kiểm tay, đề cương mới, quyền PhoAudiobook | Bảng việc tồn đã xử lý |
| 1. Mô hình lai và chạy thử | 9–22/11 | Mã mô hình lai, dữ liệu nền, chạy thử nhỏ đạt | Cổng 1, cổng địa phương |
| 2. Huấn luyện trước | 23/11–6/12 | Có mô hình nền lai; A, B, C viết xong | Cổng 2 |
| 3. Tinh chỉnh và thí nghiệm | 7/12–3/1 | Trả lời xong các câu hỏi nghiên cứu, chốt mô hình cuối | Cổng 3, số liệu được chốt |
| 4. Sản phẩm và khảo sát nghe | 4–17/1 | Web app chạy được, có điểm nghe | Đủ người nghe |
| 5. Hoàn thiện | 18–31/1 | Bản nộp, slide, demo | Nộp |

### Giai đoạn 0: Chốt nền (2–8/11)

| Việc | Ai | GPU |
|---|---|---|
| Kiểm tay 120 câu test, tạo `test_sach_v3` | Cả hai | Không |
| Nghe 6 giọng, thêm cột `gioi_tinh`, `vung_mien`, `cach_doc` vào `speakers.tsv` | Cả hai | Không |
| Điền `length_scale`: 1,09; 1,10; 1,13; 1,06; 1,07; 1,23 | Tài | Không |
| Xin quyền PhoAudiobook: chấp nhận điều khoản, tạo token đọc trên Hugging Face | Tuyền | Không |
| Dò kênh giọng địa phương hoặc tìm người đọc, soạn mẫu đồng ý | Tuyền | Không |
| Cập nhật đề cương theo mục 2.3 (thêm mô hình lai và zero-shot), hỏi hạn và thang điểm, gửi thầy | Cả hai | Không |
| Viết bảng tổng quan nghiên cứu TTS tiếng Việt, gồm cả zero-shot | Cả hai | Không |

Điều kiện xong:

- [ ] Tập test đã kiểm tay (`test_sach_v3`)
- [ ] `speakers.tsv` đủ cột
- [ ] Thầy đã xem đề cương mới và các ngưỡng đạt
- [ ] Có quyền tải PhoAudiobook
- [ ] Chọn xong 1–2 tỉnh và nguồn (kênh có xin phép hay tự thu)

### Giai đoạn 1: Mô hình lai và chạy thử (9–22/11)

| Thời gian | Việc | Ai | GPU |
|---|---|---|---|
| 9–15/11 | Viết mô hình lai và kiểm thử CPU (mục 6.4) | Tài | Không |
| 9–15/11 | Viết `build_pho_nen.py`, config `pho_nen` | Tài | Không |
| 9–15/11 | SECS-WavLM trong `danh_gia.py`; dựng val PhoAudiobook và PAB-U; chạy thử viXTTS trên vài câu | Tuyền | Không |
| 9–15/11 | Soạn kịch bản; lấy hoặc thu thử 30 phút giọng địa phương; viết `build_tu_thu.py` | Tuyền | Không |
| 16–19/11 | Máy thuê: khảo sát khoảng 11 file PhoAudiobook, chốt dấu câu, tải toàn bộ, dựng dữ liệu; chạy thử CPU và 320 mẫu dài nhất | Tài | Có |
| 17–20/11 | Chạy thử nhỏ mô hình lai (khoảng 5 giờ) | Tài | Có |
| 20–22/11 | Đo chạy thử, quyết Cổng 1; quyết có dùng ViMD không | Cả hai | Có |
| 16–22/11 | Bắt đầu thêm giọng tin tức kênh khác và giọng podcast | Tuyền | Có (Whisper, gán giọng) |

Điều kiện xong:

- [x] Kiểm thử CPU ở mục 6.4 đạt (7/11: 6 kiểm thử bắt buộc và chạy thử đầu cuối trên CPU, `matcha_prep/CODE_MO_HINH_LAI.md` mục 9)
- [ ] Qua Cổng 1 (22/11): nhánh audio mẫu học được
- [ ] Qua cổng địa phương (22/11): giọng địa phương thử có đạt không
- [ ] Bản nháp chương cơ sở lý thuyết

### Giai đoạn 2: Huấn luyện trước (23/11–6/12)

| Việc | Ai | GPU |
|---|---|---|
| Huấn luyện trước mô hình lai, tối đa 200 000 bước (khoảng 2–3 ngày) | Tài | Có |
| Đo val mỗi 25 000 bước ở hai chế độ | Tuyền | Có |
| Viết A, B, C; mở rộng `init_weights.py`; kiểm thử CPU (mục 3.5) | Tài | Không |
| Có đủ 1–2 giọng địa phương và người đọc hai kiểu, mỗi giọng khoảng 1 giờ, thu trước kỳ thi | Tuyền | Không |
| Thêm ít nhất 1 giọng podcast, 1 giọng tin tức kênh khác; giữ riêng một giọng mới cho RQ4b | Tuyền | Có (Whisper, gán giọng) |
| Tách hai bộ thu của `manh_tuan`, `hong_nhung` | Tuyền | Không |

Điều kiện xong:

- [ ] Qua Cổng 2 (6/12): chọn checkpoint nền
- [ ] Mỗi style cách đọc có ít nhất 2 giọng; có 1–2 giọng địa phương đạt, hoặc đã quyết định demo không có
- [ ] Đóng băng filelist tinh chỉnh, ghi md5
- [ ] Bản nháp chương dữ liệu

### Giai đoạn 3: Tinh chỉnh và thí nghiệm (7/12–3/1)

| Thời gian | Việc | Ai | GPU |
|---|---|---|---|
| 7–13/12 | Năm bản A, B, C (mục 3.4); C trên mô hình nền đóng băng | Tài | Có |
| 7–13/12 | Quét `w` và temperature ở hai chế độ; viết mức 4 và 6 của RQ1 | Tài | Có |
| 7–20/12 | So sánh hai chế độ trên giọng đã học (RQ4a); bộ đo thanh bản cơ bản (RQ2) | Tuyền | Có |
| 14–20/12 | Giọng mới: zero-shot so với tinh chỉnh 5/15/30/60 phút (RQ4b) | Tài | Có |
| 14–20/12 | Chạy viXTTS và F5-TTS trên PAB-U và tập test | Tuyền | Có |
| 21–27/12 | Tinh chỉnh mô hình cuối với các sửa đổi qua Cổng 3 | Tài | Có |
| 21–27/12 | Đo thanh bản đầy đủ (RQ2); hoán đổi nhịp và phong cách theo audio mẫu (RQ3); đo RQ5 | Tuyền | Có |
| 28/12–3/1 | Đo toàn bộ trên tập test và PAB-U; tùy chọn đo v2b làm mốc train từ đầu | Cả hai | Có |

Điều kiện xong:

- [ ] Qua Cổng 3 (20/12): danh sách sửa đổi đưa vào mô hình cuối
- [ ] Mô hình cuối đã chốt
- [ ] Đối chiếu xong với ngưỡng mục 5.4
- [ ] Số liệu được chốt, không chọn thêm trên tập test
- [ ] Bản nháp chương cải tiến mô hình

### Giai đoạn 4: Sản phẩm và khảo sát nghe (4–17/1)

| Việc | Ai | GPU |
|---|---|---|
| Web app theo mức bắt buộc ở mục 7 | Cả hai | Không |
| Đo RTF trên CPU, độ trễ, số yêu cầu đồng thời | Tài | Không |
| Trang khảo sát, thu ít nhất 15–20 người nghe, có người cùng quê | Tuyền | Không |
| Tính năng ấn tượng nếu còn thời gian | Cả hai | Không |

Điều kiện xong:

- [ ] Web app chạy trọn luồng trên máy khác máy phát triển
- [ ] Đủ người nghe, có MOS kèm khoảng tin cậy
- [ ] Bản nháp chương kết quả và ứng dụng

### Giai đoạn 5: Hoàn thiện (18–31/1)

| Thời gian | Việc | Ai |
|---|---|---|
| 18–24/1 | Bản báo cáo đủ, gửi thầy; phân tích MOS; sửa theo góp ý | Cả hai |
| 25–31/1 | Dự phòng; slide; tập demo; chuẩn bị câu hỏi mục 11; đóng gói mã nguồn và mô hình | Cả hai |

Điều kiện xong:

- [ ] Thầy đã góp ý bản đầy đủ
- [ ] Demo chạy được khi không có mạng
- [ ] Mỗi thành viên tự trình bày được phần của mình

**Quy tắc chuyển giai đoạn:** phần bắt buộc ở mục 9 không được bỏ qua. Phần còn lại, nếu chưa xong đúng hạn thì dùng phương án
lùi ở mục 10 và đi tiếp, không để một việc kéo trễ cả lịch.

### Cổng quyết định

| Cổng | Câu hỏi | Đạt | Không đạt |
|---|---|---|---|
| 1 (22/11) | Chạy thử: nhánh audio mẫu có học được không? Tiêu chí ở mục 6.5 | Huấn luyện trước mô hình lai | Sửa và chạy thử lại một lần; vẫn không đạt thì huấn luyện trước chỉ với ID |
| Địa phương (22/11) | Giọng địa phương thử 30 phút có đúng vùng không? Đề xuất: ít nhất 3/5 người cùng quê chấm từ 4/5 trở lên | Lấy hoặc thu đủ khoảng 1 giờ | Đổi tỉnh hoặc nguồn một lần. Vẫn không đạt thì demo không có giọng địa phương |
| 2 (6/12) | Chọn checkpoint nền nào? Tiêu chí ở mục 6.5 | Dùng làm điểm khởi tạo chung | Train tiếp từ `last.ckpt` nếu SECS còn tăng |
| 3 (20/12) | A, B, C bản nào đạt tiêu chí mục 3.4? | Đưa vào mô hình cuối | Báo kết quả âm tính kèm phân tích; dùng hệ số hiệu chỉnh |

---

## 9. Phân tầng ưu tiên

**Bắt buộc** (thiếu thì khó bảo vệ):

1. Số liệu chính thức trên tập test đã kiểm tay.
2. Mô hình nền lai: chế độ chọn giọng dùng được; chế độ audio mẫu có số đo trên người chưa gặp, kể cả khi kém.
3. Ít nhất một cải tiến mô hình có đối chứng. Bộ độ dài là cam kết của đề cương.
4. Đo thanh điệu bản cơ bản.
5. So sánh với ít nhất một hệ thống khác.
6. Khảo sát nghe đủ người.
7. Web app chạy trọn luồng.
8. Dữ liệu tái lập được, có báo cáo và tuyên bố đạo đức.

**Nên có** (để đạt điểm cao): so sánh hai chế độ và điểm hòa vốn (RQ4); zero-shot đạt ngưỡng mục 5.4; ít nhất 2 giọng mỗi
style cách đọc; hoán đổi nhịp và phong cách theo audio mẫu; đo thanh bản đầy đủ; sửa đổi A và B.

**Gây ấn tượng:** tab so sánh hai chế độ trên demo; giọng địa phương kèm xác nhận của người cùng quê; hình đường cao độ theo
vùng; cùng người đọc hai kiểu; tự kiểm lỗi và gợi ý theo nội dung; chỉ ra `ceil` che lỗi; chạy trên CPU; thẻ điều khiển
ngắt, nhịp, nhấn trên web (mục 3.7, 2a và 2b).

**Không làm:** vector giọng cố định (ECAPA) cho zero-shot; bộ dự đoán cao độ (2b ở mục 3.7 điều khiển cao độ theo thẻ, không
có bộ dự đoán); tinh chỉnh vocoder; điều khiển cảm xúc; bắt mỗi
người đọc đủ mọi style; thêm nhiều giọng chất lượng kém; phủ nhiều tỉnh; bộ phân loại vùng; dùng ViMD làm giọng chọn được.

Nếu thiếu thời gian, cắt theo thứ tự: ấn tượng về sản phẩm, mô hình chỉ bảng tra (tùy chọn), ViMD, giọng địa phương, EMA, A,
F5-TTS (giữ viXTTS). Không cắt phần bắt buộc.

---

## 10. Rủi ro

| Rủi ro | Dấu hiệu | Xử lý |
|---|---|---|
| Nhánh audio mẫu không học | Ở chạy thử, SECS không tăng hoặc không hơn audio mẫu của người khác | Kiểm mask loss và tỉ lệ bỏ ID, chạy thử lại một lần; vẫn không được thì huấn luyện trước chỉ với ID (Cổng 1) |
| Zero-shot kém sau huấn luyện trước | SECS-WavLM thấp trên val PhoAudiobook | Chế độ chọn giọng vẫn đủ cho luận văn; báo kết quả so sánh; train tiếp nếu SECS còn tăng |
| Tinh chỉnh làm nhánh audio mẫu quên | SECS ở chế độ audio mẫu giảm sau tinh chỉnh | Trộn thêm PhoAudiobook vào dữ liệu tinh chỉnh |
| VRAM 24 GB không đủ | Tràn bộ nhớ ở bước chạy thử 320 mẫu dài nhất | Batch 16, cộng dồn gradient 2 |
| Không có giọng địa phương đạt | Hết 15/11 chưa có nguồn, hoặc trượt cổng địa phương | Demo không có giọng địa phương; phần chính không đổi |
| Không bản A, B, C nào đạt | Cổng 3 | Kết quả âm tính vẫn báo cáo được nếu phân tích được nguyên nhân; có sẵn mức oracle |
| CFG gây méo tiếng hoặc hại CER | Nghe thử, CER trên val | Giảm `w`, dùng cách khác, hoặc bỏ B |
| Bộ độ dài flow chưa hội tụ | Loss độ dài trên val còn giảm | Train thêm; bộ độ dài độc lập với phần còn lại |
| Huấn luyện trước trễ | Hết 25/11 chưa chạy | Giảm trần bước; bỏ ViMD và mô hình chỉ bảng tra |
| Không đủ người nghe | Giữa tháng 1 | Mở trang khảo sát sớm, dùng AB để cần ít người hơn |
| Lỗi kết quả do dữ liệu, không do mô hình | Giọng tự thu kém bất thường | Nghe lại; kiểm tra kịch bản và mức thu |
| Chi phí GPU vượt dự kiến | Quá 100 giờ V100 | Cắt theo thứ tự ở mục 9 |

---

## 11. Câu hội đồng có thể hỏi

| Câu hỏi | Bằng chứng cần có |
|---|---|
| Nhóm đóng góp gì so với Matcha gốc? | Mô hình lai hai chế độ (mục 6); bảng mục 3.4 |
| Chọn giọng và zero-shot, cái nào tốt hơn, khi nào? | RQ4: bảng ba cách đưa giọng vào; điểm hòa vốn theo phút dữ liệu |
| Zero-shot của nhóm so với viXTTS, F5-TTS ra sao? | Bảng trên PAB-U và tập test: CER, SECS-WavLM, SMOS, tỉ lệ sai thanh, RTF |
| Vì sao không dùng vector giọng ECAPA? | P-Flow: vector cố định 0,373 so với audio mẫu 0,544; Kunešová và cộng sự [30] |
| Phong cách nằm ở đâu trong mô hình? | Hoán đổi nhịp; phong cách theo audio mẫu; cùng người đọc hai kiểu; embedding V nếu có |
| Khác biệt là do phong cách hay kênh thu? | Đối chứng hai bộ thu; dữ liệu tự thu cùng micro |
| Thay bằng Vbee thì người dùng mất gì? | Giọng địa phương, zero-shot, chạy cục bộ, tự kiểm lỗi |
| Dữ liệu YouTube có được phép dùng không? | Tuyên bố đạo đức; dữ liệu tự thu có đồng ý |
| Từng người làm phần nào? | Mỗi người tự trình bày phần của mình |

---

## 12. Quyết định còn mở

1. 6 giọng hiện tại thuộc vùng nào, giới tính gì? Cần nghe và ghi vào `speakers.tsv`.
2. Chọn 1–2 tỉnh nào, lấy từ kênh có xin phép hay tự thu?
3. Các ngưỡng ở mục 3.4, 5.4 và 6.5 là đề xuất. Cần chốt trước khi chạy, nên hỏi ý kiến thầy hướng dẫn.
4. Thầy có đồng ý với việc cập nhật đề cương, với giọng địa phương là phần phụ và zero-shot đưa vào phạm vi không?
5. Thang điểm chính thức của khoa: kế hoạch này chưa đối chiếu với thang đó.
6. Có dùng ViMD cho nhánh audio mẫu không? Quyết sau chạy thử (mục 6.2).
7. Có train mô hình chỉ bảng tra để đối chứng không (khoảng 12 giờ V100)?
8. Tỉ lệ bỏ ID và audio mẫu giữ 0,5 và 0,2, hay chỉnh sau chạy thử?
9. Đối chứng của P3 và `ct_doi_chung` chạy ở lần thuê nào? Mục 3.7: để sau lần thuê của P3 và 2b.

---

## 13. Tài liệu tham khảo

- [1] Mehta et al., Matcha-TTS, ICASSP 2024: https://arxiv.org/abs/2309.03199
- [2] Mehta et al., Should you use a probabilistic duration model in TTS? Probably!, 2024: https://arxiv.org/abs/2406.05401
- [3] Vu et al., Zero-Shot Text-to-Speech for Vietnamese (PhoAudiobook), ACL 2025: https://arxiv.org/abs/2506.01322
- [4] PhoAudiobook trên Hugging Face: https://huggingface.co/datasets/thivux/phoaudiobook
- [5] Nguyen Van Dinh et al., Multi-Dialect Vietnamese (ViMD), EMNLP 2024: https://arxiv.org/abs/2410.03458
- [6] ViMD trên Hugging Face: https://huggingface.co/datasets/nguyendv02/ViMD_Dataset
- [7] Le et al., PhoWhisper, ICLR Tiny Papers 2024: https://arxiv.org/abs/2406.02555
- [8] Benoît, Grice, Hazan, The SUS test, Speech Communication, 1996.
- [9] Grabe & Low, Durational variability in speech and the rhythm class hypothesis, 2002.
- [10] Honda, F0 and phonation types in Nghe Tinh Vietnamese tones, 2006: https://benjamins.com/catalog/slcs.211.03pha
- [11] Joint Residual Reweighting for Classifier Free Guidance in Flow-Matching Zero-Shot TTS, 2026: https://arxiv.org/abs/2606.25672
- [12] Towards Flow-Matching-based TTS without Classifier-Free Guidance, 2025: https://arxiv.org/abs/2504.20334
- [13] Vietnamese language, Wikipedia, mục biến thể ngôn ngữ: https://en.wikipedia.org/wiki/Vietnamese_language
- [14] Kim et al., Glow-TTS: A generative flow for text-to-speech via monotonic alignment search, NeurIPS 2020.
- [15] Kim, Kong, Son, Conditional variational autoencoder with adversarial learning for end-to-end text-to-speech (VITS), ICML 2021.
- [16] Kong, Kim, Bae, HiFi-GAN, NeurIPS 2020.
- [17] Lipman et al., Flow matching for generative modeling, ICLR 2023.
- [18] Tong et al., Improving and generalizing flow-based generative models with minibatch optimal transport, TMLR 2024.
- [19] Ren et al., FastSpeech 2, ICLR 2021.
- [20] Desplanques, Thienpondt, Demuynck, ECAPA-TDNN, Interspeech 2020.
- [21] Saeki et al., UTMOS: UTokyo-SaruLab system for VoiceMOS Challenge 2022, Interspeech 2022.
- [22] Radford et al., Robust speech recognition via large-scale weak supervision (Whisper), ICML 2023.
- [23] Rouard, Massa, Défossez, Hybrid Transformers for music source separation (Demucs), ICASSP 2023.
- [24] Jia et al., Transfer learning from speaker verification to multispeaker text-to-speech synthesis, NeurIPS 2018.
- [25] Chen et al., Sample efficient adaptive text-to-speech, ICLR 2019.
- [26] Chen et al., AdaSpeech: Adaptive text to speech for custom voice, ICLR 2021.
- [27] Casanova et al., YourTTS: Towards zero-shot multi-speaker TTS and zero-shot voice conversion for everyone, ICML 2022.
- [28] Kim et al., P-Flow: A fast and data-efficient zero-shot TTS through speech prompting, NeurIPS 2023: https://proceedings.neurips.cc/paper_files/paper/2023/hash/eb0965da1d2cb3fbbbb8dbbad5fa0bfc-Abstract.html
- [29] Li et al., Time-Layer Adaptive Alignment for Speaker Similarity in Flow-Matching Based Zero-Shot TTS, 2025: https://arxiv.org/abs/2511.09995
- [30] Kunešová, Hanzlíček, Matoušek, An exploration of ECAPA-TDNN and x-vector speaker representations in zero-shot multi-speaker TTS, TSD 2025: https://arxiv.org/abs/2506.20190
- [31] Wang et al., Neural codec language models are zero-shot text to speech synthesizers (VALL-E), 2023: https://arxiv.org/abs/2301.02111
- [32] Chen et al., WavLM: Large-scale self-supervised pre-training for full stack speech processing, IEEE JSTSP 2022.
- [33] viVoice và viXTTS: https://huggingface.co/datasets/capleaf/viVoice, https://huggingface.co/capleaf/viXTTS
- [34] F5-TTS tiếng Việt: https://github.com/nguyenthienhy/F5-TTS-Vietnamese
- [35] Le et al., Voicebox: Text-guided multilingual universal speech generation at scale, NeurIPS 2023: https://arxiv.org/abs/2306.15687
- [36] Chen et al., F5-TTS: A fairytaler that fakes fluent and faithful speech with flow matching, 2024: https://arxiv.org/abs/2410.06885
- [37] Du et al., CosyVoice: A scalable multilingual zero-shot text-to-speech synthesizer based on supervised semantic tokens, 2024: https://arxiv.org/abs/2407.05407
- [38] He et al., Emilia: An extensive, multilingual, and diverse speech dataset for large-scale speech generation, IEEE SLT 2024: https://arxiv.org/abs/2407.05361
- [39] Reddy, Gopal, Cutler, DNSMOS P.835: A non-intrusive perceptual objective speech quality metric to evaluate noise suppressors, ICASSP 2022.
- [40] Snyder, Chen, Povey, MUSAN: A music, speech, and noise corpus, 2015: https://arxiv.org/abs/1510.08484
- [41] Ko et al., A study on data augmentation of reverberant speech for robust speech recognition, ICASSP 2017.
- [42] VieSpeaker: A large-scale Vietnamese speaker recognition dataset beyond visual dependency, 2026: https://arxiv.org/abs/2606.24066
- [43] VoxVietnam: A large-scale multi-genre dataset for Vietnamese speaker recognition, 2025: https://arxiv.org/abs/2501.00328
- [44] F5-TTS tiếng Việt (hynt), mô hình và mã: https://huggingface.co/hynt/F5-TTS-Vietnamese-ViVoice,
  https://github.com/nguyenthienhy/F5-TTS-Vietnamese

---

## Phụ lục A. Số liệu đã có: dữ liệu và mô hình v2b

Gộp từ báo cáo tiến độ 20/10/2026 và kết quả lần train 2. Đây là số đo trên val, chưa phải số chính thức (mục 1.1).

### A.1. Nguồn

Audio từ YouTube, chỉ dùng cho nghiên cứu học thuật phi thương mại. Mỗi giọng là một người nói.

| Style | Giọng (ID) | Nguồn | Audio gốc |
|---|---|---|---|
| Sách nói | anh_khoi (0) | 3 tập truyện | 3,2 giờ |
| | hong_nhung (1) | 8 tập, 2 bộ truyện | 7,7 giờ |
| | manh_tuan (2) | 7 tập, 2 bộ truyện | 10,7 giờ |
| Tin tức | news_01 (3), news_02 (4) | 60 video bản tin của cùng một kênh; một video có 1–3 người dẫn | 11,1 giờ |
| Podcast | thuyminh (6) | 6 tập podcast có khách mời | 8,6 giờ |
| **Tổng** | **6 giọng, 3 style** | **84 file** | **41,3 giờ** |

ID 5 (news_03) có quá ít dữ liệu, không được train, chỉ dùng làm mẫu "người khác" khi gán giọng. Tập iPoiiEbFgkA của thuyminh
bị loại vì người nói chính là người khác; tập này chiếm 44 % dữ liệu thuyminh của v1.

### A.2. Lượng dữ liệu qua quy trình

| Giai đoạn | Lượng |
|---|---|
| Audio gốc | 41,3 giờ (84 file) |
| Lời của 6 giọng đích, sau gán giọng | 26,9 giờ |
| Mẫu ghép 5–15 s | 7 831 mẫu, 24,3 giờ |
| Sau lọc hai ASR và lọc chất lượng | 6 455 mẫu, 20,0 giờ |
| **Train / val** | **6 186 / 232 mẫu = 19,2 / 0,7 giờ** |

| Giọng | Style | Số tập | Mẫu train | Giờ train | Val (câu) | Tốc độ đọc (âm tiết/s) |
|---|---|---|---|---|---|---|
| anh_khoi | Sách nói | 3 | 684 | 2,24 | 40 | 3,45 |
| hong_nhung | Sách nói | 8 | 1 644 | 5,45 | 40 | 3,27 |
| manh_tuan | Sách nói | 7 | 1 817 | 4,97 | 40 | 3,01 |
| news_01 | Tin tức | 57 | 940 | 3,00 | 40 | 4,71 |
| news_02 | Tin tức | 52 | 813 | 2,65 | 40 | 4,79 |
| thuyminh | Podcast | 5 | 288 | 0,84 | 32 | 3,45 |
| **Tổng** | | | **6 186** | **19,15** | **232** | |

Mẫu có độ dài trung vị 12,1 s (3,5–15,6 s). IPA train có 22 394 dấu phẩy và 7 884 dấu chấm. Mật độ dấu câu xấp xỉ mật độ
khoảng ngừng đo trên audio: 4–5 lần mỗi 10 s ở sách nói và podcast, 3–4 lần ở tin tức.

### A.3. Các mô hình đã train

Matcha-TTS 20,9 triệu tham số, embedding giọng 64 chiều, bảng 16 giọng, HiFi-GAN universal bản có sẵn, batch 32, V100 32 GB.

| Mô hình | Dữ liệu | Huấn luyện | Ghi chú |
|---|---|---|---|
| v1 (15/10) | `data/Processed`: clip cắt sẵn, transcript PhoWhisper-large không dấu câu; 16,2 giờ train | Từ đầu, 150 epoch | Nghe hiểu được nhưng chưa giống giọng; câu ngắn hơn thật (0,78–0,92) vì không biết chỗ ngừng |
| v2 (18/10) | Làm lại từ audio gốc theo PhoAudiobook (Phụ lục B); 14,74 giờ, tối đa 3 giờ mỗi giọng | Từ đầu, 150 epoch, 22 350 bước, khoảng 5,3 giờ | 30 câu val: CER 8,6 % (audio thật 2,7 %, mel thật qua HiFi-GAN 3,3 %); temperature 0,3 cho CER 6,1 %; số bước ODE 4–64 không đổi kết quả |
| v2b (20/10) | v2, thêm hong_nhung lên 5,45 giờ và manh_tuan lên 4,97 giờ; 19,15 giờ | Tiếp 50 epoch từ v2 mốc 149, 9 700 bước, khoảng 2,3 giờ | Loss cuối: val 1,82, train 1,80. Mốc `v2b_epoch=049.ckpt` |

### A.4. Kết quả v2b trên 232 câu val

Sinh với 10 bước ODE, temperature 0,3, HiFi-GAN. CER đo bằng PhoWhisper-medium. SECS ở đây so với câu thật cùng nội dung,
khác SECS tâm ở mục 1.1. Số sau ± là khoảng tin cậy 95 %.

| | Audio thật | Mel thật qua HiFi-GAN | v2b |
|---|---|---|---|
| CER (%) | 3,6 ± 0,5 | 3,9 ± 0,4 | 5,4 ± 0,6 |
| SER (%) | 7,6 ± 0,9 | 8,3 ± 0,9 | 10,5 ± 1,1 |
| SECS so với câu thật | | 0,973 | 0,727 |
| Nhận dạng đúng giọng | 100 % | 100 % | 100 % (232/232) |
| Độ dài sinh/thật | 1,00 | 1,00 | 0,81 |
| Khoảng ngừng ≥ 0,2 s mỗi câu | 4,50 | 4,50 | 3,45 |
| RTF (V100, gồm vocoder) | | | 0,017 |

| Giọng | Giờ train | CER thật (%) | CER sinh (%) | SECS | Độ dài sinh/thật |
|---|---|---|---|---|---|
| anh_khoi | 2,24 | 3,2 | 6,8 | 0,796 | 0,80 |
| hong_nhung | 5,45 | 4,3 | 4,6 | 0,733 | 0,78 |
| manh_tuan | 4,97 | 4,7 | 6,6 | 0,774 | 0,72 |
| news_01 | 3,00 | 2,3 | 5,5 | 0,739 | 0,90 |
| news_02 | 2,65 | 2,3 | 2,9 | 0,700 | 0,90 |
| thuyminh | 0,84 | 4,9 | 5,8 | 0,597 | 0,75 |

Nhận xét đã rút ra:

- So theo cặp câu với v2: CER 6,4 → 5,4 %, SECS 0,696 → 0,727, độ dài 0,78 → 0,81. Cải thiện chủ yếu do train thêm: giọng
  không được thêm dữ liệu tốt lên ngang hoặc hơn giọng được thêm (thuyminh, không thêm: CER 8,5 → 5,8 %, SECS +0,059;
  hong_nhung, được thêm: CER không đổi, SECS +0,043; manh_tuan, được thêm: CER 8,7 → 6,6 %, SECS không đổi).
- Phần có tiếng nói nhanh hơn người thật 6–23 %. Hệ số `length_scale` theo tốc độ phát âm ghi ở giai đoạn 0. Hệ số "gợi ý"
  của `danh_gia.py` (1,11–1,38) tính cả khoảng ngừng còn thiếu nên làm câu chậm quá.
- Vocoder không phải giới hạn, nên không tinh chỉnh vocoder.

---

## Phụ lục B. Đối chiếu quy trình dữ liệu với PhoAudiobook

PhoAudiobook (Vu, Nguyen, Nguyen, ACL 2025, mục 2.1) dựng 941 giờ sách nói tiếng Việt cho TTS zero-shot. Dự án theo đúng thứ
tự các bước; chỗ nào khác đều do dữ liệu (6 giọng, 2–9 giờ mỗi giọng, tin tức nhiều người dẫn) hoặc do mô hình (Matcha, ID
giọng). Bảng này dùng cho chương phương pháp; số trong ngoặc là mục của `matcha_prep/THUE_MAY.md`.

| Bước của PhoAudiobook | Họ làm | Dự án | Lý do khác |
|---|---|---|---|
| Tách giọng khỏi nhạc nền | Demucs | Demucs trên toàn bộ audio gốc | — |
| Transcript + dấu thời gian | Whisper-large-v3 | Whisper-large-v3 trên file gốc dài (3.2) | — |
| Ghép mẫu | Nối các đoạn liền nhau thành mẫu 10–20 s | Nối các đoạn liền nhau **cùng giọng**, khoảng hở ≤ 3 s, mẫu 5–15 s; thêm dấu phẩy ở ranh giới đoạn chưa có dấu câu (3.4) | Matcha tốn bộ nhớ với mẫu dài (V100 32 GB, batch 32); đo trên 320 mẫu dài nhất ở bước chạy thử. Whisper-v3 ghi sách nói kiểu phụ đề (chỉ 4–13 % đoạn có dấu câu), nên dấu phẩy ở ranh giới đoạn đặt dấu câu đúng chỗ ngừng thật |
| Lọc transcript không khớp | Giữ mẫu khi PhoWhisper-large và Whisper-large-v3 khớp hoàn toàn | CER giữa hai ASR (sau khi bỏ hoa/thường, dấu câu) ≤ 0,10 (3.4–3.5) | Họ lọc từ 23 000 giờ gốc; ở đây CER = 0 chỉ giữ 2,7 / 21,5 giờ |
| Lọc mẫu nhiều người nói | `wav2vec2-bartpho` (mô hình ASR có tách nhiều người nói; bài không nói cách dùng) | ECAPA gán giọng cho từng đoạn, bỏ đoạn không chắc, chỉ ghép đoạn cùng giọng (3.3); tâm giọng riêng mỗi bộ thu, ngưỡng theo độ dài đoạn, clip mẫu nghe xác nhận | Không tái lập được cách dùng của họ; sách nói của họ mỗi cuốn một người đọc, còn video tin tức ở đây có 2 người dẫn nên phải gán giọng **trước** khi ghép. Lần chạy đầu một ngưỡng cho mọi độ dài loại oan đoạn ngắn (anh_khoi 36 % đoạn 1–2 s) và Đàn Hương (22–37 %), gán nhầm khách nữ cho thuyminh (nghe xác nhận) |
| Bỏ lặng thừa | Bỏ mẫu < 25 từ; cắt lặng đầu/cuối | Cắt lặng đầu/cuối (3.4); lọc tốc độ đọc 1,5–8 âm tiết/giây (3.5) | Mẫu 5 s chỉ ~15–25 từ nên ngưỡng 25 từ loại oan; tốc độ đọc thấp bắt đúng mẫu nhiều lặng |
| (riêng dự án) Từ nước ngoài | Không lọc (mô hình của họ học trên chữ viết) | Giữ mẫu có tối đa 2 từ ngoài cấu trúc âm tiết tiếng Việt (`--max-tu-la 2`) | Matcha học trên IPA của espeak; espeak đọc tên nước ngoài theo tiếng Anh ("iran" → `ɪɹˈan`) còn người đọc phát âm kiểu Việt, nên IPA lệch audio ở đúng các từ đó. Loại cả mẫu vì một từ thì mất 51 % mẫu tin tức; cho tối đa 2 từ (≈3–5 % âm của mẫu) giữ thêm ~4 giờ (news_01 2,11 → 3,30 h) |
| Chuẩn độ to | SoX (bài không ghi tham số) | −20 LUFS, một hệ số mỗi giọng | Cùng mục đích; tham số của họ không công bố |
| Chuẩn hóa văn bản | mBART-large-50 tự fine-tune: chữ thường, thêm dấu câu, đọc số | Dấu câu của Whisper-large-v3 + dấu phẩy ở ranh giới đoạn; chữ thường + đọc số bằng `vi_frontend` | Mô hình của họ không công bố (chỉ có dữ liệu `spoken_norm_pattern`) |
| Cân bằng người nói | Tối đa 4 giờ/người | Tối đa 3 giờ/giọng (v2); v2b bỏ giới hạn cho hong_nhung, manh_tuan | v2 giữ như v1 để so v1/v2; v2b là thí nghiệm thêm dữ liệu có đối chứng |
| Tần số lấy mẫu | 16 kHz | 22,05 kHz, từ audio gốc chất lượng đầy đủ | Quy ước của dự án (mel stats cố định) |
| Tập val | Theo người nói (5 người không có trong train) | Cùng giọng, rải đều các tập, bỏ câu mở/kết chương trình (3.5) | Matcha dùng ID giọng, không phải zero-shot |
| Tập test, kiểm tra tay | Mẫu đi qua cùng pipeline, nghe và kiểm tra từng mẫu | 120 câu `test_sach` cố định, văn bản Whisper-large-v3, nghe kiểm tra từng câu (4) | Giữ 120 câu nằm ngoài train của v1 để đo v1, v2, v2b công bằng; không có tập "unseen" vì không zero-shot |

---

## Phụ lục C. Mô hình nền lai: kết quả huấn luyện trước (8–10/11/2026)

Báo cáo kết thúc giai đoạn huấn luyện trước, làm điểm xuất phát cho giai đoạn tinh chỉnh giọng mục tiêu. Checkpoint được
chọn: `runs/matcha_pho_nen/checkpoints/pho_nen_step=199999.ckpt`. Số đo trên val dùng để chọn; số trên PAB-U, PAB-S đo một
lần trên checkpoint đã chọn. Số sau ± là khoảng tin cậy 95 %.

### C.1. Thay đổi so với Matcha-TTS gốc (`bd4d90d`)

Mọi thay đổi mô hình nằm sau cờ `model.audio_mau.bat`; tắt cờ thì kết quả y hệt bản gốc từng bit
(`tools_vi/kiem_thu_lai.py`). Mã đặt trong `matcha_prep/matcha_overlay/`, chép đè lên bản clone khi dựng cây.

| File | Thay đổi |
|---|---|
| `text_encoder.py` | Nhánh audio mẫu kiểu P-Flow: chiếu mel 80 → 192, đi qua cùng prenet (chạy riêng), cộng embedding đoạn (audio mẫu / âm vị), đặt **trước** âm vị trong transformer; sau transformer chỉ giữ phần âm vị để ra `mu` và độ dài. Trả thêm đầu ra trên đoạn audio mẫu (để sẵn cho A) |
| `matcha_tts.py` | Khi train: cắt ngẫu nhiên 3 s (259 khung) trong chính câu làm audio mẫu; bỏ độc lập từng mẫu ID (→ ID rỗng 1023, 0,5), audio mẫu (che, 0,2), `mu` của decoder (→ 0, 0,1); không tính prior loss và loss decoder trên đoạn audio mẫu. Khi sinh: ba chế độ (`id_audio`, `id`, `audio`) |
| `flow_matching.py` | `compute_loss` nhận `loss_mask` riêng: decoder vẫn thấy cả câu, loss bỏ đoạn audio mẫu |
| `baselightningmodule.py` | Ảnh validation sinh bằng ID + 3 s đầu của câu val |
| `configs/model/matcha.yaml` | Khối `audio_mau:` (cờ, 259 khung, tỉ lệ bỏ, ID rỗng), mặc định tắt |
| `matcha/text/symbols.py`, `cleaners.py` | Bảng 229 ký hiệu IPA tiếng Việt (`n_vocab` 256, chỉ thêm cuối); `ipa_passthrough` thay cleaner tiếng Anh |
| `monotonic_align/__init__.py` | Import MAS Cython có điều kiện, để máy Windows chạy được suy luận |

Chưa đổi: decoder U-Net (giọng chỉ ghép một lần ở đầu vào), bộ giải ODE (chưa CFG), bộ độ dài (MSE trên log), MAS, mel,
data loader, HiFi-GAN. Đây lần lượt là chỗ của A, B, C (mục 3.2).

Cấu hình `experiment=pho_nen`: `n_spks` 1024 (0–99 dự án, 100–809 PhoAudiobook, 1023 rỗng), `spk_emb_dim` 64, `out_size`
null, kích thước mạng mặc định (20,9 triệu tham số). Công cụ mới hoặc sửa trong đợt này: `build_pho_nen.py` (dựng dữ liệu),
`matcha_prep/do_moc.sh` (đo theo mốc, val và test), `danh_gia.py` (đọc dữ liệu 710 người, bỏ ma trận nhầm lẫn khi quá 30
giọng, chọn mô hình ASR), `synth_checkpoints.py` (chế độ chỉ ID cho mô hình lai), `sinh_audio_mau.py` (chọn giọng trên val
PhoAudiobook).

### C.2. Dữ liệu `data/pho_nen`

Chỉ dữ liệu công khai PhoAudiobook (chốt 8/11/2026), dựng bằng `build_pho_nen.py` trong 24 phút.

| Hạng mục | Số |
|---|---|
| Giữ sau lọc | 276 004 mẫu, 879,6 giờ |
| Bị loại | ngoài cửa sổ 10–15 s 763 827 mẫu (599,6 giờ); viết tắt, từ mượn 2 296; lặp vòng 681; ảo giác Whisper 84; tốc độ bất thường 26; trùng câu test 1 |
| Train | 275 804 mẫu, 879,0 giờ, 710 người (ID 100–809); độ dài 10–15 s, trung vị 11,3 s |
| Giờ mỗi người | thấp nhất 0,02; trung vị 0,73; cao nhất 3,95 |
| Val chọn giọng | 200 câu, 200 người đã có trong train |
| val_zs (zero-shot) | 141 câu, 5 người chưa gặp (tập validation của PhoAudiobook) |
| PAB-S / PAB-U | 262 câu, 20 người đã gặp / 121 câu, 20 người chưa gặp (tập test của PhoAudiobook, đã được tác giả nghe sửa) |
| `train_thu.txt` | 27 190 mẫu, 86,8 giờ, khoảng 8 phút mỗi người, đủ 710 người (không dùng để train; giữ làm dữ liệu trộn khi tinh chỉnh) |

md5 để dựng lại đúng: train `076a97de5f8a1aaf41191acb976f63d1`, val `5a46d0e7812d0a058222110c2a950412`, train_thu
`8d6bd37fafb697376ef27c238ab5498d`; các tsv test ghi trong `data/matcha/pho_nen/report.txt`.

### C.3. Huấn luyện

- Máy thuê RTX 3090 24 GB, 12 vCPU, 31 GB RAM. Từ đầu, Adam lr 1e-4 cố định, batch 32, fp16 trộn; batch 32 với mẫu 15 s
  không tràn bộ nhớ.
- 200 000 bước, khoảng 23,2 epoch (8 619 bước mỗi epoch), 1,83 bước/s, 30 giờ 39 phút tính cả validation.
- Không chạy thử riêng (chốt 8/11/2026): lr cố định, không lịch, nên 20 000 bước đầu của lần này chính là lần chạy thử;
  Cổng 1 đo trên các mốc 5 000–20 000.
- Validation và checkpoint mỗi 5 000 bước: 40 mốc cộng `last.ckpt`, mỗi file khoảng 240 MB (trọng số 84 MB, phần còn lại là
  trạng thái Adam). Tên mốc là `pho_nen_step=004999.ckpt` … `199999` vì Matcha ghi `step` trước khi tăng bước.

| Bước | Loss val | prior | độ dài | decoder |
|---|---|---|---|---|
| 4 999 | 1,707 | 0,997 | 0,337 | 0,373 |
| 24 999 | 1,599 | 0,985 | 0,326 | 0,288 |
| 49 999 | 1,569 | 0,982 | 0,318 | 0,269 |
| 99 999 | 1,531 | 0,980 | 0,312 | 0,240 |
| 149 999 | 1,532 | 0,977 | 0,312 | 0,243 |
| 199 999 | 1,550 | 0,978 | 0,315 | 0,258 |

Loss train ở epoch cuối: 1,578. Loss val thấp nhất quanh 100 000 bước rồi nhích lên, trong khi SECS và CER vẫn tốt dần
(C.4): loss của flow matching dao động theo nhiễu rút ngẫu nhiên, không dùng để chọn mốc.

### C.4. Đo trên val, Cổng 1 và Cổng 2

Cách đo (`matcha_prep/do_moc.sh val`): 10 bước ODE, temperature 0,3, độ dài làm tròn tích lũy, HiFi-GAN. CER bằng
PhoWhisper-large như bài PhoAudiobook. Zero-shot: SECS-WavLM bằng `microsoft/wavlm-base-plus-sv` so với audio mẫu, mỗi câu
hai bản (audio mẫu đúng người, audio mẫu người khác). Chọn giọng: SECS bằng ECAPA so với tâm giọng dựng từ 10 clip train;
audio mẫu cố định là câu train đầu tiên của mỗi người (chọn tự động, chưa nghe kiểm tra).

**Zero-shot trên val_zs** (trần SECS: audio thật so với audio mẫu đúng người 0,953; CER audio thật 0,6 %):

| Bước | SECS đúng người | SECS người khác | Hiệu | CER % |
|---|---|---|---|---|
| 4 999 | 0,813 | 0,707 | 0,106 | 28,5 |
| 9 999 | 0,860 | 0,730 | 0,131 | 12,1 |
| 14 999 | 0,863 | 0,736 | 0,127 | 8,0 |
| 19 999 | 0,896 | 0,749 | 0,147 | 6,8 |
| 24 999 | 0,901 | 0,763 | 0,138 | 4,0 |
| 49 999 | 0,923 | 0,769 | 0,154 | 2,9 |
| 74 999 | 0,934 | 0,777 | 0,158 | 2,1 |
| 99 999 | 0,935 | 0,762 | 0,173 | 2,0 |
| 124 999 | 0,935 | 0,755 | 0,180 | 2,0 |
| 149 999 | 0,941 | 0,760 | 0,181 | 1,7 |
| 174 999 | 0,942 | 0,760 | 0,182 | 1,6 |
| **199 999** | **0,943 ± 0,004** | 0,754 | **0,188 ± 0,026** | **1,1 ± 0,4** |

**Chọn giọng trên val, 200 người đã gặp** (chỉ ID / ID + audio mẫu):

| Bước | CER % | SECS tâm | Nhận dạng giọng % (trong 710) | Độ dài sinh/thật |
|---|---|---|---|---|
| Audio thật | 1,2 | 0,876 | 91,0 | — |
| Mel thật qua HiFi-GAN | 1,7 | 0,863 | 93,5 | 1,00 |
| 4 999 | 28,2 / 30,8 | 0,257 / 0,271 | 0,0 / 0,5 | 0,72 / 0,73 |
| 19 999 | 6,7 / 6,8 | 0,479 / 0,510 | 2,5 / 8,0 | 0,71 / 0,72 |
| 49 999 | 2,1 / 2,2 | 0,563 / 0,576 | 10,0 / 17,0 | 0,73 / 0,75 |
| 99 999 | 1,7 / 1,5 | 0,617 / 0,632 | 24,0 / 35,5 | 0,74 / 0,75 |
| 149 999 | 1,6 / 1,4 | 0,624 / 0,637 | 30,5 / 36,5 | 0,74 / 0,76 |
| **199 999** | **1,2 / 1,1** | **0,649 / 0,657** | **35,5 / 40,0** | 0,75 / 0,77 |

Ở mốc 199 999: số khoảng ngừng mỗi câu 2,75 / 2,92 (thật 3,99), tổng thời gian ngừng 0,85 / 0,97 s (thật 2,30 s); RTF 0,014
trên 3090, gồm vocoder.

**Cổng 1: đạt.**

1. Alignment: ảnh `alignment/0` ở lần validation bước 4 999 là một đường đơn điệu có các đoạn nằm ngang ứng với khoảng
   ngừng (ảnh trước khi train là đường thẳng đều). Lưu ý: ảnh này của Matcha vẽ đường từ độ dài **dự đoán** nên luôn đơn điệu; bằng chứng mạnh
   hơn là CER giảm từ 28,5 % (5 000 bước) xuống 4,0 % (25 000 bước), điều không thể có nếu MAS căn sai.
2. Chọn giọng nghe hiểu được: CER 6,7 % ở 20 000 bước, 1,1 % ở mốc cuối, ngang audio thật.
3. Zero-shot: SECS tăng qua các mốc; Hiệu ≥ 0,10 từ mốc đầu tiên, 0,188 ở mốc cuối.

**Quy tắc dừng và Cổng 2.** Từ 150 000 bước, SECS zero-shot chỉ tăng 0,001 mỗi 25 000 bước, nhỏ hơn sai số ±0,004, tức đã
chững cách trần 0,01; CER vẫn giảm nhẹ. Dừng ở trần 200 000 bước, không train tiếp. Cổng 2 chọn mốc **199 999**: SECS cao
nhất ở cả hai chế độ (0,943 zero-shot, 0,657 chọn giọng) và CER thấp nhất (1,1 % ở cả hai).

### C.5. Kết quả test, mốc 199 999

| Tập, chế độ | SECS (trần) | Hiệu | CER % (audio thật) |
|---|---|---|---|
| PAB-U, zero-shot, 20 người chưa gặp, 121 câu | 0,903 ± 0,010 (0,936) | 0,179 ± 0,028 | 1,0 ± 0,3 (0,5) |
| PAB-S, zero-shot, 20 người đã gặp, 262 câu | 0,932 ± 0,004 (0,950) | 0,219 ± 0,020 | 0,9 ± 0,2 (0,5) |

| PAB-S, chọn giọng, 262 câu | CER % | SECS cặp | SECS tâm | Nhận dạng giọng % | Độ dài sinh/thật | Ngừng sinh/thật |
|---|---|---|---|---|---|---|
| Audio thật | 0,5 | — | 0,850 | 74,8 [69,2–79,7] | — | — |
| Mel thật qua HiFi-GAN | 0,7 | 0,974 | 0,836 | 74,4 | 1,00 | 1,01 |
| Chỉ ID | 0,9 | 0,656 | **0,721** | **52,3** [46,3–58,3] | 0,75 | 0,63 |
| ID + audio mẫu | 0,8 | 0,668 | 0,692 | 40,1 [34,3–46,1] | 0,77 | 0,68 |

Audio thật của PAB-S chỉ nhận đúng 74,8 % (val: 91 %) vì câu test thu khác đợt với clip train dựng tâm giọng. Chưa có số
viXTTS trên PAB-U, nên ngưỡng mục 5.4 (CER zero-shot ≤ viXTTS) chưa kết luận được.

### C.6. Nhận xét

1. **Tiếng Việt học tốt.** CER 0,8–1,1 % ở mọi chế độ và mọi tập, sát audio thật. Đây là phần mô hình nền phải mang sang
   tinh chỉnh.
2. **Độ giống giọng ở mức trung bình.** Nghe thử ngày 10/11/2026 (Tài, app Gradio): giống giọng kém ở cả ba chế độ. Số ECAPA
   khớp với tai: SECS tâm 0,657 so với 0,876 của audio thật, nhận dạng đúng 40 % so với 91 %. SECS-WavLM-base cao (0,90–0,94)
   nhưng gây hiểu lầm: hai người **khác nhau** đã được 0,71–0,78, nên thang này chỉ dùng so tương đối giữa các mốc. Từ nay lấy
   ECAPA và SMOS làm chính cho độ giống giọng; zero-shot chưa có số ECAPA, bổ sung ở lần đo sau.
3. **Nguyên nhân có khả năng nhất**, xếp theo tác động: (a) decoder chỉ nhận giọng một lần ở đầu vào U-Net, ở chế độ
   zero-shot thì chỉ gián tiếp qua `mu` (sửa đổi A); (b) temperature 0,3 kéo về giọng "trung bình" và chưa có CFG (sửa đổi B;
   với v2, temperature 0,667 cho SECS cặp 0,717 so với 0,685 ở 0,3); (c) 710 người, trung vị 0,73 giờ mỗi người, có người
   chỉ khoảng 1 phút (P-Flow: 2 456 người); (d) audio mẫu 3 s, chọn tự động. Vocoder không phải nguyên nhân (mel thật qua
   HiFi-GAN: SECS cặp 0,974–0,975).
4. **Chỉ ID yếu nhất**, đúng như tỉ lệ bỏ dự kiến (chỉ 10 % mẫu train ở điều kiện này). Nghe và đo 10 câu ở mốc 134 999: 4
   người bị sinh giọng trầm hơn thật (80–100 Hz) và khàn; hai giọng nữ 178 và 194 Hz thành khoảng 85 Hz, thêm audio mẫu thì
   về lại 149 và 163 Hz.
5. **ID + audio mẫu so với chỉ ID phụ thuộc audio mẫu.** Trên val, ID + audio mẫu hơn ở mọi mốc từ 10 000 bước (SECS tâm
   +0,01–0,05, nhận dạng +1,5–11,5 điểm); trên PAB-S thì ngược lại (0,692 so với 0,721; 40 % so với 52 %). Audio mẫu cố định
   chọn tự động kéo giọng về một bản ghi cụ thể. Bài học cho tinh chỉnh: audio mẫu cố định của mỗi giọng phải chọn bằng tai;
   RQ4(a) cần thử nhiều audio mẫu.
6. **Độ dài và khoảng ngừng lệch có hệ thống.** Độ dài sinh/thật 0,70–0,77 gần như không đổi từ 5 000 đến 200 000 bước; số
   khoảng ngừng chỉ bằng 0,59–0,73 bản thật (từ 25 000 bước). Train thêm không sửa được, nên đây là sai lệch của bộ độ dài chứ không phải thiếu
   bước: dữ kiện trực tiếp cho RQ1 và cho C.

### C.7. Quyết định và chuyển sang tinh chỉnh

**Chấp nhận mô hình nền này** làm điểm xuất phát, không huấn luyện trước lại. Lý do: phần khó nhất (chữ, thanh điệu) đã
học tốt; A, B, C được thiết kế để gắn vào khi tinh chỉnh (mục 3.2); train lại tốn thêm khoảng 30 giờ GPU cộng dựng dữ liệu,
mà muốn khá hơn rõ phải thêm người nói hoặc tăng kích thước mạng, không chắc được lợi trước hạn 31/1/2027. Hạn chế độ giống
giọng ghi vào báo cáo kèm số ECAPA.

Việc trước và trong giai đoạn tinh chỉnh:

| Việc | Ghi chú |
|---|---|
| Nghe lại với temperature 0,667 và 1,0 | Trên app ở máy nhà, không cần train |
| Viết B (CFG khi sinh) | **Xong 10/11/2026**: code và kiểm thử 1–7 đạt (`matcha_prep/CODE_MO_HINH_LAI.md` bước 11). Nghe trên app (Tài, mốc 199 999, temperature 0,3): `w` = 3–4 làm giống giọng rõ hơn ở zero-shot. Mới là cảm nhận, chưa có số: đo SECS ECAPA, CER bằng `do_moc.sh` (`CFG_W`, `CFG_KIEU`) ở lần thuê máy tới, quét tới `w` = 4 |
| Viết A, C, `init_weights.py`, `get_durations_from_trained_model.py` | **A và `init_weights.py` xong 10/11/2026** (`matcha_prep/CODE_MO_HINH_LAI.md` bước 12, kiểm thử 1–8 đạt). C xong 11/11/2026 (bước 13, kiểm thử 1–9 đạt); không cần `get_durations_from_trained_model.py` (độ dài MAS tính ngay lúc train, mục 3.2 C) |
| Dữ liệu trộn khi tinh chỉnh | Dựng lại PhoAudiobook ở máy thuê, kiểm md5 ở C.2; dùng `train_thu.txt` (8 phút × 710 người) để phần trộn phủ nhiều người, giữ và học được zero-shot |
| Audio mẫu cố định của giọng dự án | **Xong 11/11/2026** cho 5 giọng (Tài chọn bằng tai, cột `audio_mau` của `speakers.tsv`; đều là câu train, không thuộc val). Mô hình chỉ nhận 3 s có nhiều tiếng nói nhất (`tools_vi/audio_mau.py`). hong_nhung (tập 1) và manh_tuan (chien-tranh-1) lấy từ một trong hai bộ thu của giọng đó. thuyminh tạm bỏ khỏi giọng mục tiêu (`trang_thai = bo`), bổ sung sau; audio mẫu đã chọn (câu bị loại khỏi train vì hai ASR lệch, dựng riêng như `build_da_giong.py`) giữ ở `matcha_prep/audio_mau/thuyminh_v2_000095.wav` |
| Đo C trên mô hình nền đóng băng (`pho_nen_c`, mốc 49 999) | **11/11/2026: không đạt, chỉ vì CER** (quy tắc `matcha_prep/THUE_MAY.md` 11.6). Độ dài sinh/thật 0,75 / 0,77 → 0,96 / 0,96, ngừng sinh/thật 0,69 / 0,73 → 0,99 / 1,02, SECS tâm 0,649 / 0,657 → 0,661 / 0,666, nhận dạng 35,5 / 40,0 → 42,5 / 44,5 %; CER 1,2 / 1,1 → 2,4 / 2,1, zero-shot 1,1 → 2,2 (SECS 0,943 → 0,945). Đang quét temperature độ dài 0,7 và 0,5 |
| Tinh chỉnh `ct_abc` | 11/11/2026: mốc 19 999 không hơn 9 999, nên ba bản so ở mốc 9 999 (hai bản còn lại train 10 000 bước). CFG `w` = 3 làm CER chọn giọng tăng 2,3–2,8 điểm, SECS tâm chỉ +0,007–0,015: đo thêm `w` = 2. `ct_doi_chung` để sau demo (Tài quyết 11/11: demo `ct_abc` trước, đối chứng dành cho báo cáo; 10 000 bước, khoảng 2 giờ). **Trả máy 12/11/2026**: đã kéo về `runs/matcha_{pho_nen_c,ct_abc,ct_a}` (`ct_a` tới mốc 9 999, chưa đo) và `do_cong3/listen_{nen,ct}_{val,zs}`, khớp checksum. Lần thuê sau: train `ct_doi_chung`, đo `ct_a`, quét `DUR_T` 0,7 / 0,5 trên `pho_nen_c`, CFG `w` = 2 (THUE_MAY.md 11.1–11.4 rồi 11.6–11.7) |
| So với v2b (mô hình chỉ train trên dữ liệu dự án) | 12/11/2026, Tài nghe thấy `ct_a` không hơn v2b. SECS cặp (ECAPA, cùng 200 câu val, t = 0,3, HiFi-GAN; so được vì không phụ thuộc tâm giọng): v2b 0,748, `ct_abc` 19 999 chỉ ID 0,750, ID + audio mẫu 0,710 (hong_nhung 0,738 → 0,690, manh_tuan 0,801 → 0,705: hai giọng có hai bộ thu, audio mẫu cố định lấy từ một bộ). CER và SECS tâm không so được (v2b chấm bằng PhoWhisper-medium, tâm 30 clip). Mỗi câu dự án v2b thấy khoảng 200 lần, `ct_a` khoảng 16 lần. Cần đo lại v2b bằng cùng giao thức khi thuê máy |
| Đo trước/sau A, B | Cùng giao thức `do_moc.sh test` trên PAB-U, PAB-S; thêm SECS ECAPA cho zero-shot và SMOS. Mốc so sánh là C.5 |
| viXTTS trên PAB-U | Tuyền, tuần 14–20/12 (mục 8); cùng audio mẫu, cùng PhoWhisper-large |

Kỳ vọng: tinh chỉnh trên giọng dự án làm tốt chế độ chọn giọng của các giọng đó (nhiều phút đến nhiều giờ mỗi giọng), nhưng
tự nó không làm zero-shot tốt lên, có thể còn kém đi nếu không trộn PhoAudiobook. Zero-shot cải thiện được nhờ B và A, khó
đạt mức viXTTS hay F5-TTS vì giới hạn 710 người và 21 triệu tham số.

### C.8. Vị trí file

| Nội dung | Ở đâu |
|---|---|
| 41 checkpoint, tensorboard, `.hydra/config.yaml` | `runs/matcha_pho_nen/` |
| Kết quả val (wav + `danh_gia*/bao_cao.md`) | `listen_nen_zs/`, `listen_nen_val/` |
| Kết quả test | `listen_test_pabu/`, `listen_test_pabs_zs/`, `listen_test_pabs/` |
| Filelist, tsv, `report.txt`, metadata | `data/matcha/pho_nen/` |
| Wav để đo lại zero-shot (936 file: val, audio mẫu cố định, val_zs, test) | `data/matcha/pho_nen/wavs/`. Đo lại chế độ chọn giọng cần đủ dữ liệu train (tâm giọng 10 clip mỗi người) |
| Bảng ID PhoAudiobook; danh sách giọng cho demo | `matcha_prep/speakers_pho.tsv`; `data/matcha/pho_nen/speakers_demo_nen.tsv` (200 người val kèm audio mẫu) |
| Log dựng máy, dựng dữ liệu | `runs/setup_cai.log`, `runs/setup_pho_nen.log` |
| Demo trên máy nhà | Dựng cây bằng `matcha_prep/dung_cay_thu.py --out E:/Research/Final/_demo_nen`, chạy `tools_vi/app.py` với checkpoint trên, `--speakers` danh sách demo, `--vocoders hifigan` |
