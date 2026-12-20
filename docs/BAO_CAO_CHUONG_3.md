# Chương 3. Phương pháp nghiên cứu

<!-- Bản nháp 01/12/2026, cho báo cáo giữa kỳ.
- Bố cục theo yêu cầu 01/12/2026: 3.1 kiến trúc hệ thống (thêm, bớt, điều chỉnh so với Matcha-TTS gốc), 3.2 dữ liệu
  (PhoAudiobook; quy trình dữ liệu tự thu thập lấy từ PhoAudiobook rồi phân tích), 3.3 vocoder, 3.4 tóm tắt và hiện trạng.
  Bản "Xây dựng bộ dữ liệu" trước đó lưu tại _luu_tru/tai_lieu_cu/BAO_CAO_CHUONG_3_ban_01-12-2026_du_lieu.md.
- Chuyển khỏi chương này (đưa vào chương 4 khi viết): các tập đánh giá và chống rò rỉ (Bảng 3.18 cũ), đặc trưng phong cách
  trên audio thật (Bảng 3.20 cũ), kết quả chọn mốc. Chi tiết từng bước dữ liệu (Bảng 3.5–3.7, 3.10–3.14 cũ) rút còn Bảng 3.5–3.7.
- Chỉ trình bày phương pháp đang dùng cho ứng dụng. Tên nội bộ ↔ bài: pho_nen_step=199999 = mô hình nền (giai đoạn 1);
  pho_nen_c_step=049999 = giai đoạn 2; ct_abc_step=019999 = mô hình tinh chỉnh (giai đoạn 3); K1 = trung bình 16 mẫu độ
  dài; thẻ 2a = thẻ điều khiển nhịp; g_00050000 = HiFi-GAN tinh chỉnh. Không đưa vào: P3, 2b, mô hình nền 400k.
- Nguồn: KE_HOACH mục 3.2, 3.6, 3.7 (P1, 2a), 6.1–6.3, Phụ lục B, C; configs/model/matcha.yaml,
  configs/experiment/{pho_nen,pho_nen_c,ct_doi_chung,ct_abc}.yaml; mã overlay (text_encoder.py, decoder.py,
  duration_flow.py, matcha_tts.py, tools_vi/synth_checkpoints.py, app.py, audio_mau.py); số liệu dữ liệu như bản trước.
  Số tham số: tính từ kích thước lớp (A 345 344; bộ độ dài flow 609 793; bộ tất định 395 009).
- Chương 1 và 2 còn trỏ vào số mục cũ của chương 3, cần sửa khi được yêu cầu: chương 1 "mục 3.1" → 3.2.1, "mục 3.4" và
  "mục 3.4.3" → 3.1.2; chương 2 "mục 3.3" (cuối 2.8.1) và "mục 3.3.1" → 3.2.3, "mục 3.4.2" → 3.2.3, "mục 3.4" và
  "mục 3.4.3" → 3.1.2, "mục 3.2.1, 3.6.1" → 3.2.2, "mục 3.2.3" (hai bộ truyện của cùng người đọc) → 3.2.1,
  "mục 3.8" và "mục 3.8.2" → chương 4, "mục 3.7" → chương 4.
- "Hình 3.x (cần vẽ)" là chỗ đặt hình, kèm mô tả. -->

Chương này trình bày phương pháp của đề tài theo ba phần: kiến trúc hệ thống và các thay đổi so với Matcha-TTS gốc (mục
3.1), dữ liệu (mục 3.2) và vocoder (mục 3.3). Lý thuyết của từng thành phần đã nêu ở chương 2; chương này chỉ mô tả cách đề
tài áp dụng và sửa đổi. Thiết lập đo và kết quả ở chương 4.

**Hình 3.1 (cần vẽ).** Sơ đồ tổng thể. Nửa trên là huấn luyện, gồm ba khối nối tiếp: "1. Huấn luyện trước trên PhoAudiobook
(879 giờ, 710 người)" → "2. Học bộ độ dài flow trên mô hình nền đóng băng" → "3. Tinh chỉnh trên 5 giọng mục tiêu trộn
PhoAudiobook". Nửa dưới là suy luận: văn bản → xử lý văn bản (IPA) → mô hình âm học → mel → vocoder → sóng âm. Mô hình âm học
nhận một trong hai đầu vào giọng: "ID + audio mẫu cố định" (chọn giọng) hoặc "audio mẫu tải lên" (zero-shot). Vocoder rẽ hai
nhánh: "HiFi-GAN tinh chỉnh" cho chọn giọng, "HiFi-GAN universal" cho zero-shot.

## 3.1. Kiến trúc hệ thống

### 3.1.1. Tổng quan

Hệ thống giữ ba khối như Hình 2.1: xử lý văn bản, mô hình âm học và vocoder. Mô hình âm học là Matcha-TTS [1] (mục 2.4),
được mở rộng thành một **mô hình lai**: cùng một bộ trọng số nhận giọng theo hai đường, ID giọng và audio mẫu (khoảng 3 giây
tiếng nói của người cần bắt chước). ID mang cách đọc học từ hàng giờ dữ liệu của một giọng; audio mẫu cho phép đọc bằng
giọng chưa từng học (mục 2.6.4). Hệ thống vì vậy có hai chế độ:

- **Chọn giọng** (chế độ chính): người dùng chọn một giọng đã học; mô hình nhận ID của giọng và một audio mẫu cố định của
  giọng đó.
- **Zero-shot** (phần mở rộng): người dùng tải lên khoảng 3 giây tiếng nói của một người bất kỳ; mô hình chỉ nhận audio mẫu.

Bảng 3.1 tóm tắt các điểm đề tài thêm, bớt và điều chỉnh so với Matcha-TTS gốc (phiên bản `bd4d90d`). Mọi thay đổi trong
mô hình đặt sau cờ cấu hình; tắt hết cờ thì mô hình cho kết quả y hệt bản gốc, điều này được kiểm bằng thử nghiệm trên CPU.

**Bảng 3.1.** Thay đổi so với Matcha-TTS gốc

| Thành phần | Matcha-TTS gốc | Đề tài | Mục |
|---|---|---|---|
| Đầu vào văn bản | Bộ làm sạch và bảng ký hiệu tiếng Anh | **Thay** bằng IPA tiếng Việt tính sẵn bằng eSpeak NG, bảng 229 ký hiệu | 3.1.2 |
| Giọng ở bộ mã hóa | Embedding ID | Giữ, thêm một hàng "ID rỗng"; **thêm** nhánh audio mẫu đặt trước âm vị | 3.1.3 |
| Giọng ở decoder | Vector ID ghép một lần ở đầu vào U-Net | Giữ; **thêm** vector giọng vào mọi khối (sửa đổi A) | 3.1.4 |
| Bộ dự đoán độ dài | Tất định, sai số bình phương trên log độ dài | **Thay** bằng bộ độ dài flow matching (sửa đổi C) | 3.1.5 |
| Hàm mất mát | Prior loss, loss độ dài, loss OT-CFM trên cả câu | **Bỏ** đoạn làm audio mẫu khỏi prior loss và loss decoder; loss độ dài theo OT-CFM | 3.1.3, 3.1.5 |
| Huấn luyện | Một lần, điều kiện giọng luôn có | **Thêm** bỏ ngẫu nhiên ID, audio mẫu, μ; ba giai đoạn | 3.1.3, 3.1.7 |
| Sinh | Một dự đoán mỗi bước Euler; làm tròn lên độ dài từng ký hiệu | **Thêm** classifier-free guidance (sửa đổi B), thẻ điều khiển nhịp; độ dài lấy trung bình nhiều mẫu, làm tròn cộng dồn | 3.1.6, 3.1.8 |
| Vocoder | HiFi-GAN universal | Universal cho zero-shot; **thêm** bản tinh chỉnh trên mel GTA cho chọn giọng | 3.3 |

Phần giữ nguyên: kích thước mạng mặc định (Bảng 2.4), MAS và prior loss (mục 2.4.3), decoder U-Net và bộ giải Euler, cấu
hình mel (Bảng 2.1). Mô hình nền có 20,9 triệu tham số. Sửa đổi A thêm khoảng 0,35 triệu; bộ độ dài flow có khoảng 0,61
triệu tham số, thay cho 0,40 triệu của bộ tất định.

**Hình 3.2 (cần vẽ).** Kiến trúc mô hình âm học của đề tài, vẽ trên nền Hình 2.5 và tô màu các phần thêm: nhánh audio mẫu
(chiếu 80 → 192, prenet chung, embedding đoạn) đặt trước âm vị ở bộ mã hóa; bộ độ dài flow thay bộ tất định; vector giọng
[ID ; trung bình đầu ra bộ mã hóa trên audio mẫu] qua MLP, cộng vào embedding thời gian của decoder.

### 3.1.2. Đầu vào văn bản

Văn bản đi qua cùng một đường mã khi dựng dữ liệu và khi sinh trên ứng dụng, nên mô hình không gặp chuỗi ký hiệu lạ lúc
dùng. Đường mã gồm bốn bước:

1. Chuẩn hóa Unicode về dạng NFC.
2. Chuẩn hóa số, ngày tháng, giờ, đơn vị, ký hiệu và chữ viết tắt bằng bộ luật của đề tài (mục 2.2.4); hạ chữ thường.
3. Tách từ theo khoảng trắng; dấu câu gắn vào từ đứng trước.
4. Phiên âm bằng eSpeak NG [33] bản 1.52, biến thể `vi` (giọng Bắc), giữ dấu câu. Phiên bản được cố định trên mọi máy, vì
   hai phiên bản có thể phiên âm khác nhau mà không báo lỗi.

```text
Đầu vào   : Ngày 2/9/2024 lúc 14:30, ông Pierre đến Hà Nội.
Chuẩn hóa : ngày hai tháng chín năm hai nghìn không trăm hai mươi tư lúc mười bốn giờ ba mươi phút, ông pierre đến hà nội.
IPA       : ŋˈa2j hˈaːj tˈaːɜŋ t͡ʃˈiɜn nˈam hˈaːj ŋˈi2n xˌoŋ t͡ʃˈam hˈaːj mˈy͡əj t̪ˈy lˌuɜc mˈy͡ə2j bˈoɜn zˈəː2 bˈaː
            mˈy͡əj fˈuɜt̪, ˈoŋ pɪˈe͡ə ɗˌeɜn hˈaː2 nˈo6j.
```

Thanh điệu được ghi bằng một ký hiệu sau nguyên âm chính, ví dụ *ngày* → `ŋˈa2j` (huyền), *nội* → `nˈo6j` (nặng). Bảng ký
hiệu của mô hình gồm 229 ký hiệu (dấu câu, khoảng trắng, chữ cái, chữ số làm ký hiệu thanh, ký hiệu IPA) và chỉ được thêm vào
cuối, để ID của ký hiệu cũ không đổi. IPA được tính sẵn và ghi vào danh sách huấn luyện, thay cho bộ làm sạch tiếng Anh của
Matcha-TTS.

eSpeak NG đọc từ nước ngoài theo luật gần với tiếng Anh (*pierre* → `pɪˈe͡ə`), khác cách người Việt đọc. Đề tài không dùng
từ điển phiên âm viết tay: cách đọc các từ này, nếu có, phải do mô hình học từ dữ liệu. Dữ liệu chỉ giữ mẫu có tối đa 2 từ
lạ (mục 3.2.3).

### 3.1.3. Mô hình lai: ID giọng và audio mẫu

**Bảng ID.** Embedding 64 chiều, 1 024 hàng: 0–99 cho giọng dự án (5 giọng mục tiêu dùng ID 0–4), 100–809 cho 710 người đọc
PhoAudiobook, hàng 1 023 là ID rỗng, tức "không có ID". Như Matcha-TTS nhiều giọng, embedding ID được ghép vào bộ mã hóa và
vào đầu vào decoder.

**Nhánh audio mẫu** theo P-Flow [16] (mục 2.6.3):

- **Cắt audio mẫu khi huấn luyện:** mỗi câu được cắt ngẫu nhiên một đoạn 3 giây (259 khung mel) trong chính câu đó. Câu
  ngắn hơn khoảng 4 giây không được cắt, để phần còn lại đủ dài cho hàm mất mát.
- **Đường đi trong bộ mã hóa:** mel của audio mẫu qua một lớp chiếu 80 → 192 kênh và qua chính prenet của âm vị (chạy
  riêng), cộng một embedding phân biệt đoạn audio mẫu với đoạn âm vị, rồi được đặt **trước** chuỗi âm vị trong transformer.
  Nhờ attention, mỗi âm vị nhìn được audio mẫu. Sau transformer chỉ giữ phần âm vị để tính μ và độ dài, nên MAS, bộ độ dài
  và decoder chạy như cũ.
- **Hàm mất mát:** đoạn làm audio mẫu bị bỏ khỏi prior loss và loss decoder; decoder vẫn thấy cả câu. Theo P-Flow, thiếu
  bước này thì mô hình chỉ học chép lại audio mẫu [16].

P-Flow cũng cho thấy audio mẫu cho độ giống giọng với người chưa gặp cao hơn rõ so với một vector giọng cố định [16], nên đề
tài không dùng vector giọng cố định (như vector ECAPA) cho zero-shot.

**Bỏ điều kiện ngẫu nhiên khi huấn luyện**, độc lập theo từng mẫu:

- ID với xác suất 0,5, thay bằng ID rỗng;
- audio mẫu với xác suất 0,2, che khỏi attention;
- μ của decoder với xác suất 0,1, thay bằng 0 (dùng cho CFG, mục 3.1.6).

Với hai xác suất đầu, khoảng 40 % mẫu có cả ID lẫn audio mẫu, 40 % chỉ có audio mẫu, 10 % chỉ có ID và 10 % không có thông
tin giọng. Nhờ vậy một mô hình học được cả hai chế độ sinh lẫn nhánh không điều kiện.

**Khi sinh** (Bảng 3.2), audio mẫu được lấy là cửa sổ 3 giây có nhiều khung tiếng nói nhất của file, tính mel và chuẩn hóa
bằng thống kê mel của dữ liệu huấn luyện. Audio tải lên được chuẩn độ to về −20 LUFS như dữ liệu huấn luyện. Không cần văn
bản của audio mẫu.

**Bảng 3.2.** Đầu vào giọng theo chế độ

| Chế độ | ID | Audio mẫu |
|---|---|---|
| Chọn giọng | ID của giọng | Một câu trong dữ liệu train của giọng, do nhóm nghe và chọn |
| Zero-shot | ID rỗng | Audio người dùng tải lên |

### 3.1.4. Sửa đổi A: đưa giọng vào mọi khối decoder

Ở Matcha-TTS gốc, vector giọng chỉ được ghép một lần ở đầu vào U-Net; ở chế độ zero-shot, decoder chỉ nhận giọng gián tiếp
qua μ (mục 2.4.9). Sửa đổi A đưa một vector giọng vào mọi khối:

$$\mathbf{g} = \big[\,\mathbf{e}_{\text{ID}}\,;\ \bar{\mathbf{h}}_{\text{mẫu}}\,\big] \in \mathbb{R}^{320}, \qquad
\mathbf{t}' = \mathbf{t} + \text{MLP}(\mathbf{g}),$$

trong đó:

- $\mathbf{e}_{\text{ID}}$ là embedding ID 64 chiều (ID rỗng khi không có ID);
- $\bar{\mathbf{h}}_{\text{mẫu}}$ là trung bình đầu ra bộ mã hóa trên đoạn audio mẫu, 256 chiều (192 kênh của bộ mã hóa và
  64 kênh ID đã ghép); bằng 0 khi không có audio mẫu hoặc khi μ bị bỏ;
- $\mathbf{t}$ là embedding thời gian 1 024 chiều của decoder. MLP gồm hai lớp tuyến tính 320 → 256 → 1 024 với hàm SiLU.

Embedding thời gian đi vào mọi khối resnet của U-Net, nên vector giọng cũng vào mọi khối. Lớp cuối của MLP khởi tạo bằng 0,
nên khi tinh chỉnh từ mô hình nền, mô hình bắt đầu y hệt mô hình nền. Cơ sở của sửa đổi: trong TTS zero-shot dùng flow
matching, thông tin giọng phân bố không đều qua các lớp và các bước sinh [18].

### 3.1.5. Sửa đổi C: bộ độ dài flow matching

Bộ độ dài tất định học sai số bình phương trên log độ dài nên dự đoán trung bình nhân, làm lời nói ngắn đi (mục 2.7.1). Sửa
đổi C thay nó bằng một mô hình flow matching nhỏ trên log độ dài của từng ký hiệu, theo hướng của Mehta et al. [5] (mục
2.7.2):

- **Đích:** log độ dài lấy từ MAS, như bộ tất định. Khác biệt duy nhất là mô hình học cả phân bố thay vì một giá trị.
- **Mạng ước lượng vận tốc:** cùng cỡ bộ độ dài gốc, gồm hai lớp tích chập (256 kênh, nhân 3) kèm ReLU, LayerNorm, dropout
  0,1, rồi chiếu về 1 kênh. Đầu vào là $[\mathbf{z}_t ; \mathbf{h}]$, với $\mathbf{h}$ là đầu ra bộ mã hóa đã tách gradient,
  đã chứa ID và thông tin từ audio mẫu. Bước thời gian $t$ qua embedding sin và MLP, cộng vào đặc trưng sau mỗi lớp tích
  chập. Lớp chiếu cuối khởi tạo bằng 0.
- **Hàm mất mát:** OT-CFM (mục 2.3.5) trên từng ký hiệu, có mask, thay cho loss độ dài của Matcha-TTS.
- **Khi sinh:** giải Euler 10 bước từ nhiễu $\mathcal{N}(0, 1)$ ra log độ dài, rồi đổi sang số khung (mục 3.1.8).

Vì $\mathbf{h}$ mang thông tin từ audio mẫu, nhịp đọc có thể đi theo audio mẫu; P-Flow nêu đây là điểm còn hạn chế ở bộ độ
dài tất định của họ [16].

### 3.1.6. Sửa đổi B: classifier-free guidance khi sinh

Mô hình đã học nhánh không điều kiện nhờ bỏ điều kiện khi huấn luyện (mục 3.1.3), nên áp dụng được CFG (mục 2.7.3) mà không
phải huấn luyện thêm. Nhánh không điều kiện dùng ID rỗng và không có audio mẫu, tức điều kiện chiếm khoảng 10 % mẫu khi
huấn luyện; μ của nhánh này được tính lại không có thông tin giọng. Hai nhánh dùng chung độ dài và nhiễu ban đầu. Hệ số
$\gamma$ là tham số lúc sinh: $\gamma = 0$ cho kết quả y hệt khi không có CFG, còn $\gamma > 0$ làm mỗi bước Euler chạy
decoder hai lần. Giá trị dùng trên ứng dụng được chọn theo số đo ở chương 4.

### 3.1.7. Quy trình huấn luyện

Mô hình được huấn luyện qua ba giai đoạn nối tiếp (Bảng 3.3). Cả ba dùng Adam, tốc độ học $10^{-4}$ cố định, batch 32. Mốc
dùng cho ứng dụng ở mỗi giai đoạn được chọn theo quy tắc ở chương 4.

**Bảng 3.3.** Ba giai đoạn huấn luyện

| Giai đoạn | Khởi tạo | Phần được học | Dữ liệu | Số bước |
|---|---|---|---|---|
| 1. Huấn luyện trước mô hình nền lai | Ngẫu nhiên | Toàn bộ, bộ độ dài tất định | PhoAudiobook, 879 giờ, 710 người (mục 3.2.2) | 200 000 |
| 2. Học bộ độ dài flow | Mô hình nền, bỏ bộ độ dài tất định | Chỉ bộ độ dài flow; phần còn lại đóng băng | Như giai đoạn 1 | 50 000 |
| 3. Tinh chỉnh | Kết quả giai đoạn 2, thêm MLP của sửa đổi A | Toàn bộ | Tập tinh chỉnh 123,4 giờ (mục 3.2.4) | 20 000 |

- **Giai đoạn 2** làm được vì bộ độ dài vốn tách gradient khỏi phần còn lại (mục 2.4.4): học nó trên mô hình nền đóng băng
  không làm đổi bộ mã hóa và decoder. Độ dài đích là MAS tính ngay lúc huấn luyện từ chính mô hình nền, với cùng cách cắt
  audio mẫu và bỏ điều kiện, nên bộ flow học trong đúng điều kiện mà bộ tất định đã học.
- **Giai đoạn 3** dạy 5 giọng mục tiêu. Dữ liệu dự án được trộn với PhoAudiobook để mô hình không quên cách bắt chước giọng
  lạ từ audio mẫu.

### 3.1.8. Suy luận

Cấu hình sinh của ứng dụng:

- **Decoder:** 10 bước Euler, nhiễu ban đầu nhân temperature 0,3 (mục 2.3.5).
- **Độ dài:** bộ độ dài flow sinh 16 mẫu độ dài cho mỗi câu. Mỗi ký hiệu lấy trung bình của 16 mẫu **theo giây**, không
  theo log, nên ước lượng kỳ vọng độ dài và không mắc độ hụt ở mục 2.7.1 (mục 2.7.2). Số khung được làm tròn cộng dồn, thay
  cho làm tròn lên từng ký hiệu của Matcha-TTS gốc, để tổng độ dài câu không bị cộng thêm tới một khung cho mỗi ký hiệu.
- **Văn bản dài** được gộp thành các đoạn 80–250 ký tự theo ranh giới câu rồi sinh lần lượt, cho gần với độ dài câu huấn
  luyện (5–15 giây).
- **Thẻ điều khiển nhịp** (Bảng 3.4) được gõ thẳng trong văn bản và xử lý ở khâu tính độ dài, không cần huấn luyện. Không có
  thẻ thì đầu ra không đổi.
- **Vocoder** theo chế độ (mục 3.3).

**Bảng 3.4.** Thẻ điều khiển nhịp

| Thẻ | Tác dụng |
|---|---|
| `[ngắt]`, `[ngắt 0,6]` | Chèn một chỗ ngừng. Mặc định bằng độ dài ngừng trung bình ở dấu phẩy của phong cách (sách nói 0,71 s, tin tức 0,32 s), hoặc theo số giây ghi trong thẻ |
| `[chậm]…[/chậm]`, `[nhanh]…[/nhanh]` | Nhân độ dài các ký hiệu trong cụm với 1,25 hoặc 0,8 |
| `[nhấn]…[/nhấn]` | Kéo dài từ 1,2 lần và tăng mel của từ thêm 3 dB trước vocoder |

## 3.2. Dữ liệu

### 3.2.1. Phong cách và các giọng mục tiêu

Trong đề tài, **phong cách** là nhãn của một nhóm giọng mà người dùng chọn trên ứng dụng. Mô hình không nhận nhãn phong cách;
mỗi giọng mang sẵn cách đọc của nhóm mình qua ID, nên phong cách được quyết định ở khâu dữ liệu: chọn người đọc nào, đọc loại
nội dung gì. Phong cách chính là sách nói, tin tức và podcast; giọng địa phương là phần phụ (mục 1.5).

**Bảng 3.5.** Các giọng mục tiêu đang được huấn luyện

| Giọng | ID | Phong cách | Nguồn | Train (mẫu / giờ) |
|---|---|---|---|---|
| Anh Khôi | 0 | Sách nói | 3 tập của một bộ truyện | 684 / 2,24 |
| Hồng Nhung | 1 | Sách nói | 2 bộ truyện thu ở hai thời điểm khác nhau | 1 644 / 5,45 |
| Mạnh Tuấn | 2 | Sách nói | 2 bộ truyện thu ở hai thời điểm khác nhau | 1 817 / 4,97 |
| news_01 | 3 | Tin tức | 57 video của một kênh | 940 / 3,00 |
| news_02 | 4 | Tin tức | 52 video, cùng kênh với news_01 | 813 / 2,65 |
| **Tổng** | | | | **5 898 / 18,31** |

Mỗi giọng còn 40 câu val. Giọng podcast Thùy Minh đã qua quy trình nhưng chưa đủ dữ liệu để huấn luyện (mục 3.4).

### 3.2.2. PhoAudiobook

PhoAudiobook [11] (mục 2.8.1) được dùng ở ba chỗ (Bảng 3.6). Trước khi dùng, đề tài thêm các bước sau:

- **Cửa sổ độ dài 10–15 s.** Bản phát hành có hai cụm độ dài: mẫu ghép 10–20 s và đoạn ngắn dưới 10 s trùng nội dung với mẫu
  ghép. Đề tài bỏ cụm ngắn để mô hình không học trùng nội dung, và bỏ phần 15–20 s (khoảng 7 % số giờ của cụm dài) vì mẫu
  dài tốn bộ nhớ khi huấn luyện với batch 32.
- **Lọc văn bản** bằng chính các bộ lọc của dữ liệu dự án (mục 3.2.3): câu bịa của Whisper, lặp vòng, tốc độ đọc bất
  thường, quá 2 từ lạ, trùng câu test của dự án. Các bộ lọc loại thêm 3 088 mẫu, khoảng 10 giờ. Không lọc lại bằng hai ASR,
  vì nhóm tác giả đã chỉ giữ các mẫu mà hai ASR khớp hoàn toàn.
- **Âm thanh:** đổi từ 16 kHz lên 22,05 kHz. Mel chỉ dùng dải 0–8 kHz, trùng giới hạn trên của audio 16 kHz, nên hai nguồn
  dữ liệu có cùng dải tần ở đầu vào mô hình. Độ to được chuẩn về −20 LUFS theo từng người đọc.
- **ID:** mỗi người đọc nhận một ID cố định trong dải 100–809.

**Bảng 3.6.** Cách dùng PhoAudiobook

| Dùng cho | Phần dữ liệu | Quy mô |
|---|---|---|
| Huấn luyện trước (giai đoạn 1, 2) | Tập train sau lọc | 275 804 mẫu, 879,0 giờ, 710 người |
| Trộn khi tinh chỉnh (giai đoạn 3) | Khoảng 8 phút của mỗi người trong đủ 710 người, lấy từ tập train | 27 190 mẫu, 86,8 giờ |
| Đánh giá (chương 4) | Tập validation (5 người chưa gặp) và hai tập test PAB-S, PAB-U | 141, 262 và 121 câu |

Số giờ mỗi người đọc trong tập train lệch mạnh: trung vị 0,73 giờ, cao nhất 3,95 giờ; 189 người (27 %) có dưới 15 phút.

### 3.2.3. Quy trình xử lý dữ liệu tự thu thập

Dữ liệu dự án hiện lấy từ YouTube: 84 file, 41,3 giờ sách nói, tin tức và podcast. Quy trình xử lý đi theo đúng thứ tự các
bước của PhoAudiobook (mục 2.8.1), và điều chỉnh ở những chỗ dữ liệu của đề tài khác: ít giọng, mỗi giọng vài giờ, video tin
tức có nhiều người dẫn, và mô hình học trên IPA thay vì chữ viết (Bảng 3.7).

**Bảng 3.7.** Quy trình của đề tài đối chiếu với PhoAudiobook

| Bước | PhoAudiobook [11] | Đề tài | Lý do khác |
|---|---|---|---|
| Tách nhạc nền | Demucs [20] | Như PhoAudiobook | — |
| Văn bản và mốc thời gian | Whisper-large-v3 [21] | Như PhoAudiobook, chạy trên file dài | — |
| Lọc nhiều người nói | wav2vec2-bartpho, sau khi ghép | Gán giọng bằng ECAPA-TDNN [8], [70] cho từng đoạn, **trước** khi ghép | Một video tin tức có 1–3 người dẫn |
| Ghép mẫu | Đoạn liền nhau, mẫu 10–20 s | Đoạn liền nhau **cùng giọng**, cách nhau tối đa 3 s, mẫu 5–15 s; thêm dấu phẩy ở chỗ nối | Mẫu dài tốn bộ nhớ khi huấn luyện; văn bản sách nói thiếu dấu câu ở chỗ ngừng |
| Lọc văn bản | Whisper-large-v3 và PhoWhisper-large [6] khớp hoàn toàn | CER giữa hai văn bản không quá 0,10 | Khớp hoàn toàn chỉ giữ 12,5 % số giờ |
| Mẫu ngắn, lặng thừa | Bỏ mẫu dưới 25 từ; cắt lặng hai đầu | Cắt lặng hai đầu; bỏ mẫu có tốc độ đọc ngoài 1,5–8 âm tiết/s | Mẫu 5 s chỉ có khoảng 15–25 từ |
| Từ nước ngoài | Không lọc | Giữ mẫu có tối đa 2 từ lạ | IPA lệch lời đọc ở các từ này (mục 3.1.2) |
| Chuẩn hóa văn bản | Mô hình sinh chuỗi, chưa công bố | Bộ luật của đề tài (mục 3.1.2) | — |
| Chuẩn độ to | SoX | −20 LUFS theo ITU-R BS.1770 [72] bằng pyloudnorm [71], một hệ số cho mỗi giọng | Giữ chênh lệch độ to tự nhiên giữa các câu |
| Cân bằng người nói | Tối đa 4 giờ mỗi người | Tối đa 3 giờ train mỗi giọng, trừ Hồng Nhung và Mạnh Tuấn | — |
| Tần số lấy mẫu | 16 kHz | 22,05 kHz, từ audio gốc | Cấu hình mel của mô hình (mục 2.1.2) |

Bốn điểm khác chính được phân tích dưới đây.

**1. Gán giọng trước khi ghép.** Mỗi cuốn sách của PhoAudiobook chỉ có một người đọc, nên lọc sau khi ghép là đủ. Video tin
tức của đề tài có 1–3 người dẫn, nên mỗi đoạn Whisper được gán giọng trước, và bước ghép chỉ nối các đoạn cùng giọng:

- Tâm của mỗi giọng là trung bình embedding ECAPA của 100 clip mẫu đã được nghe xác nhận, bỏ 10 % clip xa tâm nhất. Giọng có
  hai bộ truyện thì mỗi bộ có một tâm riêng.
- Embedding của đoạn càng ngắn càng dao động, nên ngưỡng được tính theo độ dài đoạn $L$:

  $$\theta(L) = \max\Big(P_5\big(\text{mẩu của chính giọng}\big),\; P_{99}\big(\text{mẩu của người khác}\big)\Big),$$

  với $P_5$, $P_{99}$ là phân vị 5 % và 99 % của độ giống với tâm, đo trên clip mẫu cắt thành mẩu dài 1; 1,5; 2; 3 và 5 s.
  Vế đầu nhắm giữ khoảng 95 % đoạn của đúng người; vế sau giữ an toàn ở những độ dài mà người đúng và người khác chồng lấn.
- Một đoạn được nhận khi độ giống không thấp hơn ngưỡng và, với file có nhiều người dẫn, hơn ứng viên thứ hai ít nhất 0,10.
  Đoạn ngắn hơn 1 s không được gán.

**2. Dấu phẩy ở chỗ nối.** Với sách nói, Whisper-large-v3 ghi văn bản theo kiểu phụ đề: chỉ 4–13 % đoạn kết thúc bằng dấu
câu, so với 66 % ở tin tức. Ranh giới đoạn của Whisper lại là chỗ ngừng tự nhiên, nên đề tài thêm dấu phẩy ở chỗ nối nếu đoạn
chưa kết thúc bằng dấu câu. Nhờ vậy văn bản huấn luyện có dấu câu ở đúng chỗ ngừng, là tín hiệu chính để mô hình học ngắt
nghỉ (mục 2.2.3). Sau bước này, mật độ dấu câu xấp xỉ mật độ khoảng ngừng: khoảng 4–5 lần mỗi 10 giây ở sách nói, 3–4 lần ở
tin tức.

**3. Ngưỡng lọc hai ASR.** Ở dữ liệu dự án, ngưỡng khớp hoàn toàn của PhoAudiobook chỉ giữ 2,68 trong 21,38 giờ (12,5 %), và
thiên lệch theo phong cách: tin tức giữ 19–25 % số giờ, Anh Khôi và Hồng Nhung chỉ 4–5 %. Ngưỡng CER 0,10 giữ 20,01 giờ
(93,6 %); năm giọng mục tiêu giữ 94–98 % số giờ của mình. CER giữa hai ASR đo mức đồng ý của hai mô hình, không đo độ đúng
của văn bản; phần bị loại là gì vẫn còn phải kiểm (mục 3.4).

**4. Tối đa 2 từ lạ.** Một từ được coi là từ lạ nếu không theo cấu trúc âm tiết tiếng Việt hoặc chứa *f*, *j*, *w*, *z*.
Loại cả mẫu chỉ vì một từ lạ thì tin tức mất 51 % số mẫu; cho phép tối đa 2 từ lạ, chiếm khoảng 3–5 % số âm của mẫu, giữ
thêm khoảng 4 giờ.

Bảng 3.8 cho thấy lượng dữ liệu còn lại qua các bước.

**Bảng 3.8.** Lượng dữ liệu dự án qua quy trình (giờ)

| Giọng | Audio gốc | Đã gán giọng | Mẫu ghép | Giữ sau lọc | Train |
|---|---|---|---|---|---|
| Anh Khôi | 3,19 | 2,65 | 2,46 | 2,37 | 2,24 |
| Hồng Nhung | 7,73 | 6,59 | 6,03 | 5,59 | 5,45 |
| Mạnh Tuấn | 10,74 | 7,17 | 5,88 | 5,08 | 4,97 |
| news_01 + news_02 | 11,05 | 8,81 | 8,56 | 6,04 | 5,65 |
| Thùy Minh | 8,6 | 1,70 | 1,40 | 0,94 | (0,84) |
| **Tổng** | **41,3** | **26,92** | **24,33** | **20,01** | **18,31 (5 giọng)** |

*"Giữ sau lọc" gồm cả val. Hai giọng tin tức dùng chung 60 video nên gộp một dòng; news_01 bị giới hạn 3 giờ train. Thùy
Minh chưa đưa vào huấn luyện.*

Mỗi nguồn mất dữ liệu ở một bước khác nhau: podcast có khách mời mất ở bước gán giọng (chỉ 24 % thời lượng là của người dẫn
chính), tin tức mất ở bộ lọc từ lạ, Mạnh Tuấn mất ở bước gán giọng và bước ghép.

### 3.2.4. Tập tinh chỉnh

Giai đoạn 3 dùng dữ liệu dự án trộn với phần trộn của PhoAudiobook (Bảng 3.9). Dữ liệu dự án được lặp 2 lần để chiếm khoảng
30 % số giờ; phần PhoAudiobook phủ đủ 710 người để mô hình giữ được khả năng bắt chước giọng lạ.

**Bảng 3.9.** Thành phần tập tinh chỉnh

| Phần | Dòng | Giờ | Tỉ lệ số giờ |
|---|---|---|---|
| 5 giọng mục tiêu, mỗi mẫu lặp 2 lần | 11 796 | 36,6 | 29,7 % |
| PhoAudiobook, khoảng 8 phút mỗi người, 710 người | 27 190 | 86,8 | 70,3 % |
| **Tổng** | **38 986** | **123,4** | |

## 3.3. Vocoder

Hệ thống dùng HiFi-GAN V1 [4] (mục 2.5) với hai bản, mỗi chế độ một bản (Bảng 3.10).

**Bảng 3.10.** Vocoder theo chế độ

| Chế độ | Vocoder | Hệ số khử nhiễu nền |
|---|---|---|
| Chọn giọng | HiFi-GAN tinh chỉnh trên mel GTA của 5 giọng mục tiêu | 0,00025 (mặc định của Matcha-TTS) |
| Zero-shot | HiFi-GAN universal | 0,02 |

### 3.3.1. HiFi-GAN universal

Bản universal do tác giả HiFi-GAN phát hành, huấn luyện sẵn trên dữ liệu nhiều người nói (mục 2.5.5). Bản này có cùng cấu
hình mel với mô hình âm học (Bảng 2.1), nên dùng trực tiếp được. Đầu ra đi qua bộ khử nhiễu nền có sẵn trong mã Matcha-TTS
[1]: phổ của tiếng do vocoder sinh ra khi mel đầu vào bằng 0 được coi là nhiễu nền đặc trưng của vocoder, rồi được nhân với
một hệ số và trừ khỏi phổ đầu ra. Chế độ zero-shot dùng hệ số 0,02, chọn qua nghe so sánh (chương 4).

### 3.3.2. Tinh chỉnh trên mel GTA

Bản universal chưa gặp các giọng mục tiêu, và chưa gặp mel do Matcha-TTS sinh ra, vốn mượt hơn mel thật (mục 2.5.5). Đề tài
tinh chỉnh HiFi-GAN theo cách bài báo gốc làm với Tacotron 2 [4]:

- **Mel GTA:** mô hình âm học sau giai đoạn 3 sinh mel với độ dài từng ký hiệu lấy từ MAS trên mel thật, thay cho độ dài dự
  đoán. Mel sinh ra vì thế dài bằng mel thật và khớp từng khung với audio thật. Decoder chạy như trên ứng dụng: chế độ chọn
  giọng, 10 bước Euler, temperature 0,3.
- **Dữ liệu:** 5 giọng mục tiêu, 5 898 câu train (18,31 giờ) và 200 câu val.
- **Khởi tạo:** bộ sinh và bộ phân biệt của bản universal.
- **Huấn luyện:** hàm mất mát như bản gốc (mục 2.5.4); AdamW ($\beta_1 = 0{,}8$, $\beta_2 = 0{,}99$), tốc độ học $10^{-4}$
  nhân 0,999 sau mỗi epoch, batch 16, đoạn 8 192 mẫu, tối đa 100 000 bước, lưu mỗi 5 000 bước. Mốc dùng cho ứng dụng được
  chọn theo quy tắc ở chương 4.

Chỉ vocoder được huấn luyện; mô hình âm học giữ nguyên. Bản tinh chỉnh chỉ học 5 giọng mục tiêu và học đúng loại mel mà mô
hình sinh ra cho các giọng đó, nên chế độ zero-shot vẫn dùng bản universal.

## 3.4. Tóm tắt và hiện trạng

Phương pháp của đề tài gồm:

- **Mô hình âm học lai** trên nền Matcha-TTS: nhánh audio mẫu kiểu P-Flow cùng bảng ID, vector giọng vào mọi khối decoder
  (sửa đổi A), bộ độ dài flow matching (sửa đổi C) và CFG khi sinh (sửa đổi B); huấn luyện qua ba giai đoạn; khi sinh lấy
  trung bình nhiều mẫu độ dài và hỗ trợ thẻ điều khiển nhịp.
- **Dữ liệu:** 879 giờ PhoAudiobook cho huấn luyện trước; 5 giọng mục tiêu của 2 phong cách, 18,31 giờ train, dựng bằng quy
  trình theo PhoAudiobook có điều chỉnh cho dữ liệu nhiều người dẫn và cho đầu vào IPA.
- **Vocoder theo chế độ:** HiFi-GAN tinh chỉnh trên mel GTA cho chọn giọng, bản universal cho zero-shot.

Đến giữa kỳ, các phần sau còn mở và sẽ được bổ sung trước báo cáo cuối kỳ:

- **Phong cách và giọng.** Mới có 2 trong 3 phong cách chính. Giọng podcast Thùy Minh chỉ còn 0,84 giờ train sau lọc. Hai
  giọng tin tức cùng một kênh; theo cao độ trung vị (177 và 223 Hz), cả hai thuộc dải giọng nữ, chưa được nghe xác nhận. Như
  vậy phong cách đang trùng một phần với giới tính và kênh thu, điều RQ3 phải tính đến.
- **Dữ liệu dự kiến bổ sung:** giọng tin tức từ kênh khác, ưu tiên giọng nam; giọng podcast chỉ có một người nói; thêm giọng
  sách nói; một giọng mới giữ riêng khoảng 70 phút để so tinh chỉnh với zero-shot (RQ4b); một người tự thu 30 phút tin tức và
  30 phút truyện với cùng micro, cùng phòng (RQ3); 1–2 giọng địa phương. Giọng mới từ internet đi qua đúng quy trình ở mục
  3.2.3. Dữ liệu tự thu dùng kịch bản khoảng 360 đoạn 5–15 s mỗi người, có văn bản đồng ý của người đọc; văn bản đã biết
  trước nên không cần bộ lọc hai ASR.
- **Kiểm tra dữ liệu (RQ5).** Chưa nghe kiểm 120 câu test; chưa có hai người nghe độc lập. Còn phải đo: gán giọng đúng đến
  đâu, văn bản train đúng đến đâu so với văn bản đã nghe sửa, bộ lọc hai ASR loại lỗi nhận dạng thật hay loại cả cách đọc khó
  nhận dạng, và khoảng ngừng của audio gốc có được giữ không.

---

### Tài liệu trích trong chương 3

Số tài liệu giữ như chương 1 và chương 2; [70]–[72] là tài liệu mới của chương này.

[1] S. Mehta, R. Tu, J. Beskow, É. Székely, and G. E. Henter, "Matcha-TTS: A fast TTS architecture with conditional flow
matching," in *Proc. IEEE ICASSP*, 2024, pp. 11341–11345.

[4] J. Kong, J. Kim, and J. Bae, "HiFi-GAN: Generative adversarial networks for efficient and high fidelity speech
synthesis," in *Proc. NeurIPS*, vol. 33, 2020, pp. 17022–17033.

[5] S. Mehta, H. Lameris, R. Punmiya, J. Beskow, É. Székely, and G. E. Henter, "Should you use a probabilistic duration
model in TTS? Probably! Especially for spontaneous speech," in *Proc. Interspeech*, 2024. https://arxiv.org/abs/2406.05401

[6] T.-T. Le, L. T. Nguyen, and D. Q. Nguyen, "PhoWhisper: Automatic speech recognition for Vietnamese," in *Proc. ICLR
Tiny Papers Track*, 2024.

[8] B. Desplanques, J. Thienpondt, and K. Demuynck, "ECAPA-TDNN: Emphasized channel attention, propagation and aggregation
in TDNN based speaker verification," in *Proc. Interspeech*, 2020, pp. 3830–3834.

[11] T. Vu, L. T. Nguyen, and D. Q. Nguyen, "Zero-shot text-to-speech for Vietnamese," in *Proc. 63rd Annu. Meeting Assoc.
Comput. Linguistics (Vol. 2: Short Papers)*, Vienna, Austria, 2025, pp. 1042–1049.

[16] S. Kim et al., "P-Flow: A fast and data-efficient zero-shot TTS through speech prompting," in *Proc. NeurIPS*, 2023.

[18] Li et al., "Time-layer adaptive alignment for speaker similarity in flow-matching based zero-shot TTS,"
arXiv:2511.09995, 2025.

[20] S. Rouard, F. Massa, and A. Défossez, "Hybrid transformers for music source separation," in *Proc. IEEE ICASSP*, 2023.

[21] A. Radford et al., "Robust speech recognition via large-scale weak supervision," in *Proc. ICML*, 2023.

[33] eSpeak NG, "eSpeak NG text-to-speech," GitHub. https://github.com/espeak-ng/espeak-ng

[70] M. Ravanelli et al., "SpeechBrain: A general-purpose speech toolkit," arXiv:2106.04624, 2021.

[71] C. J. Steinmetz and J. D. Reiss, "pyloudnorm: A simple yet flexible loudness meter in Python," in *Proc. 150th AES
Convention*, 2021.

[72] ITU-R, "Algorithms to measure audio programme loudness and true-peak audio level," Recommendation BS.1770-4, 2015.
