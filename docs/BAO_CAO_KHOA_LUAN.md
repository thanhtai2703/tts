# Chương 1. Tổng quan về đề tài

<!-- Bản nháp: 1.2 và 1.3 viết 29/11/2026; 1.4 và 1.5 viết 01/12/2026, bám mục "Đối tượng nghiên cứu" và "Phạm vi đề tài"
của đề cương, cập nhật theo hướng đang làm (mô hình lai ID + audio mẫu; phong cách theo cách đọc là phần chính, giọng địa
phương là phần phụ như mục 3.1). Trích dẫn [1]–[11] giữ số của đề cương; [12] trở đi là tài liệu mới, liệt kê cuối file,
đánh số lại khi gộp danh mục chung; [33] lấy số của chương 2. "mục X.X" là chỗ trỏ tới chương kết quả, điền sau.
Bố cục 5 chương (01/12/2026): 1 Tổng quan về đề tài, 2 Cơ sở lý thuyết, 3 Phương pháp nghiên cứu, 4 Thực nghiệm và đánh
giá, 5 Kết luận. -->

## 1.2. Đặt vấn đề

Tổng hợp tiếng nói (Text-to-Speech, TTS) là công nghệ chuyển văn bản thành lời nói. TTS hiện có mặt trong sách nói, đọc tin
tự động, học liệu số, trợ lý ảo, tổng đài và các công cụ hỗ trợ người khiếm thị. Ở những ứng dụng này, đọc đúng chữ mới là
yêu cầu đầu tiên. Mỗi loại nội dung còn cần một cách đọc phù hợp: bản tin cần giọng rõ ràng, tốc độ đều, ngắt nghỉ gọn;
truyện và sách nói cần nhịp chậm hơn, khoảng ngừng dài hơn và ngữ điệu biến hóa hơn. Khóa luận gọi cách đọc đặc trưng này,
gồm tốc độ, nhịp, chỗ ngắt nghỉ và ngữ điệu, là **phong cách**. Phong cách có thể gắn với thể loại nội dung (sách nói, tin
tức, podcast) hoặc với cách nói của một địa phương. Vì vậy người dùng thường chọn giọng theo mục đích sử dụng, và mỗi giọng
được kỳ vọng mang sẵn một cách đọc.

Xây dựng một hệ thống như vậy cho tiếng Việt gặp ba nhóm khó khăn.

**Dữ liệu.** Mỗi giọng phải học được cả âm sắc lẫn cách đọc của người đọc, nhưng dữ liệu của một giọng thường chỉ có vài
giờ. Phần lớn dữ liệu lại đến từ những nguồn không được thu âm cho TTS, như sách nói và video trực tuyến: lẫn nhạc nền, có
nhiều người nói, không kèm văn bản khớp chính xác. Mỗi giọng cũng thường chỉ có một nguồn thu. Khi đó, khác biệt nghe được
giữa hai nhóm giọng có thể đến từ phong cách đọc thật, nhưng cũng có thể chỉ đến từ micro, phòng thu, cách xử lý âm thanh
của kênh, hay giới tính của người đọc. Nếu không tách được các yếu tố này thì khó khẳng định mô hình đã học được phong cách.

**Đặc thù tiếng Việt.** Tiếng Việt là ngôn ngữ có thanh điệu: thanh mang nghĩa từ vựng và nằm trên cùng đường cao độ (F0)
với ngữ điệu của câu. Mô hình phải tái tạo ngữ điệu và nhịp của từng cách đọc mà không làm sai thanh, vì sai thanh là sai
nghĩa. Nhịp và khoảng ngừng cũng mang thông tin: ngừng sai chỗ làm câu khó hiểu, mất khoảng ngừng làm lời đọc dồn dập. Văn
bản thực tế còn chứa số, ngày tháng và từ viết tắt cần chuẩn hóa trước khi đọc. Trong khi đó, các báo cáo chất lượng TTS
tiếng Việt hiện nay phần lớn dừng ở độ dễ hiểu và độ tự nhiên, ít tách riêng độ đúng thanh điệu và nhịp điệu.

**Triển khai.** Các dịch vụ TTS thương mại cho tiếng Việt có giọng đọc tốt, nhưng là hệ thống đóng: danh sách giọng do nhà
cung cấp quyết định, người dùng thường không tự thêm được giọng riêng, và văn bản phải gửi lên máy chủ. Hướng mở gần đây là
TTS _zero-shot_, tức đọc bằng giọng của một người chưa có trong dữ liệu huấn luyện, chỉ từ vài giây ghi âm của người đó. Với
tiếng Việt đã có bộ dữ liệu sách nói công khai PhoAudiobook [11], cùng các mô hình như viXTTS [12] và các bản F5-TTS [13]
huấn luyện cho tiếng Việt [14]. Tuy vậy, các mô hình này có hàng trăm triệu tham số nên khó chạy nhanh trên máy không có
GPU. Mô hình tự hồi quy như XTTS [15] còn có thể sinh thừa: trên các câu ngắn của tập VIVOS, XTTS-v2 có tỉ lệ lỗi từ tới
37,81 % do sinh thừa ở cuối câu [11]. Ngoài ra, ở chế độ zero-shot, cách đọc đi theo đoạn ghi âm được đưa vào, nên người
dùng không có một lựa chọn ổn định kiểu "giọng đọc sách nói" hay "giọng đọc tin".

Về phía mô hình, Matcha-TTS [1] là mô hình âm học không tự hồi quy, huấn luyện bằng flow matching [3]. Mô hình chỉ khoảng 20
triệu tham số và sinh mel-spectrogram trong khoảng mười bước giải phương trình vi phân, nên đủ nhanh để chạy trên máy tính cá
nhân không có GPU. Matcha giữ độ dài của từng âm vị một cách tường minh. Nhờ vậy nhịp và chỗ ngừng đo được và điều khiển được
trực tiếp, và mô hình không mắc kiểu lỗi sinh thừa của mô hình tự hồi quy. P-Flow [16], cùng dòng kiến trúc với Matcha, cho
thấy chỉ cần đặt một đoạn ghi âm ngắn của người nói, gọi là **audio mẫu** (speech prompt), trước chuỗi âm vị trong bộ mã hóa
văn bản là mô hình học được zero-shot với lượng dữ liệu vừa phải: huấn luyện trên khoảng 256 giờ của LibriTTS, P-Flow đạt độ
giống giọng gần VALL-E [17], một mô hình dùng 60 000 giờ. Như vậy có thể dùng chính PhoAudiobook, khoảng 900 giờ của hơn
700 người đọc, để thêm chế độ zero-shot vào một mô hình nhỏ.

Tuy vậy, Matcha-TTS gốc chỉ nhận giọng qua ID, nên chỉ đọc được các giọng đã học, và còn ba hạn chế ảnh hưởng trực tiếp tới
chất lượng cách đọc:

- Bộ dự đoán độ dài là tất định, học bằng sai số bình phương trên log độ dài, nên dự đoán gần trung vị và có xu hướng rút
  ngắn lời nói khi độ dài âm vị và khoảng ngừng biến thiên mạnh [5]. Khảo sát trên mô hình nền của nhóm (mục X.X) cho thấy
  câu sinh ra chỉ dài khoảng 75 % câu thật, số chỗ ngừng khoảng 70 %, và tổng thời gian ngừng chưa tới một nửa. Tỉ lệ độ dài
  gần như không đổi suốt quá trình huấn luyện, từ 5 000 tới 200 000 bước, nên đây là sai lệch có hệ thống chứ không phải do
  mô hình chưa học đủ.
- Thông tin giọng chỉ được đưa vào một lần, ở đầu vào của bộ giải mã. Ở chế độ zero-shot, bộ giải mã chỉ nhận giọng gián
  tiếp qua đầu ra của bộ mã hóa văn bản, trong khi nghiên cứu gần đây cho thấy thông tin giọng phân bố không đều qua các lớp
  và các bước sinh [18].
- Khi sinh, núm điều chỉnh duy nhất là temperature của nhiễu đầu vào, vốn đánh đổi độ rõ lấy độ giống giọng.

Từ các phân tích trên, bài toán của khóa luận là xây dựng một hệ thống TTS tiếng Việt nhiều giọng, nhóm theo phong cách, trên
một mô hình đủ nhỏ để tự triển khai, sao cho:

1. mỗi giọng chọn theo ID giữ được cả âm sắc lẫn cách đọc của người đọc gốc, đọc đúng nội dung và đúng thanh;
2. cùng mô hình đó đọc được giọng của một người mới từ khoảng 3 giây audio mẫu;
3. mỗi cải tiến được chứng minh bằng so sánh có đối chứng trên cùng dữ liệu và cùng tập kiểm tra, với tiêu chí đặt trước khi
   đo.

Chế độ chọn giọng là trọng tâm, vì đó là cách người dùng chọn phong cách. Chế độ zero-shot là phần mở rộng, tận dụng dữ liệu
nhiều người đọc của PhoAudiobook.

Đề tài mang lại hai nhóm giá trị.

**Về khoa học:**

- Một mô hình lai ID + audio mẫu trên Matcha-TTS cho tiếng Việt. Hai chế độ được so sánh trên cùng một bộ trọng số, cùng câu,
  cùng người nói, nên biết được khi nào nên dùng chế độ nào.
- Số liệu có đối chứng cho từng sửa đổi, trong đó có đánh giá mô hình độ dài xác suất trên một ngôn ngữ thanh điệu.
- Một giao thức đánh giá tách riêng thanh điệu, nhịp và độ giống giọng, cùng phân tích khác biệt giữa các phong cách đến từ
  người đọc hay từ kênh thu.

**Về thực tiễn:**

- Một quy trình dựng dữ liệu TTS tái lập được từ nguồn thực tế, dùng lại được khi thêm giọng mới.
- Một mô hình nhỏ chạy cục bộ, không phụ thuộc dịch vụ bên ngoài, kèm ứng dụng web: chọn phong cách rồi chọn giọng, đọc bằng
  giọng mới từ audio mẫu, đánh dấu chỗ ngắt, tốc độ và từ cần nhấn.

## 1.3. Mục tiêu đề tài

**Mục tiêu tổng quát.** Xây dựng một hệ thống tổng hợp tiếng nói tiếng Việt nhiều giọng dựa trên Matcha-TTS cải tiến, trong
đó các giọng được nhóm theo phong cách đọc. Người dùng nhập văn bản, chọn phong cách rồi chọn giọng, và nhận âm thanh mang
đúng âm sắc và cách đọc của người đọc gốc. Ngoài các giọng có sẵn, hệ thống đọc được giọng của một người mới từ khoảng 3 giây
audio mẫu. Toàn bộ hệ thống chạy được trên máy không có GPU.

**Mục tiêu cụ thể.**

1. **Dữ liệu.** Xây dựng quy trình dựng dữ liệu TTS tái lập được từ nguồn thực tế (sách nói, video trực tuyến, corpus công
   khai). Quy trình gồm tách nhạc nền [20], nhận dạng tiếng nói [21], [6], gán người nói bằng embedding giọng [8], đối chiếu
   hai mô hình nhận dạng để phát hiện lỗi văn bản, và giữ khoảng ngừng tự nhiên của người đọc. Từ quy trình này dựng:
   - bộ giọng thuộc các phong cách đọc phổ biến như sách nói và tin tức, ghi rõ giới tính và nguồn thu của từng giọng để
     tách được phong cách khỏi kênh thu;
   - một tập kiểm tra cố định, được kiểm tay, không trùng với dữ liệu huấn luyện.
2. **Mô hình nền lai.** Mở rộng Matcha-TTS để nhận thông tin giọng theo hai đường, ID của giọng và audio mẫu, rồi huấn luyện
   trước trên PhoAudiobook.
   - Một bộ trọng số phục vụ hai chế độ: chọn giọng (chế độ chính) và zero-shot (chế độ mở rộng).
   - Giọng mới được bổ sung bằng tinh chỉnh ngắn, không phải huấn luyện lại từ đầu.
3. **Cải tiến có đối chứng.** Đề xuất và đánh giá các sửa đổi, mỗi sửa đổi nhắm vào một lỗi đo được:
   - bộ dự đoán độ dài xác suất bằng flow matching, cho nhịp và khoảng ngừng;
   - đưa thông tin giọng vào mọi khối của bộ giải mã, cho độ giống giọng;
   - classifier-free guidance [19] khi sinh, thêm một cách điều chỉnh ngoài temperature.

   Mỗi sửa đổi được so với bản đối chứng cùng dữ liệu, cùng điểm khởi tạo và cùng số bước huấn luyện, với tiêu chí đạt viết
   trước khi đo. Kết quả không đạt cũng được báo cáo và phân tích nguyên nhân. Các cải thiện chất lượng nghe cho giọng đã học
   (tinh chỉnh vocoder HiFi-GAN [4], cách lấy độ dài khi sinh, câu ngắn) theo cùng nguyên tắc.

4. **Đánh giá.** Xây dựng bộ đánh giá khách quan và chủ quan, gồm:
   - độ dễ hiểu (CER);
   - độ giống giọng, so với mốc sàn là giọng người lạ và mốc trần là bản ghi khác của chính người đó;
   - nhịp và khoảng ngừng;
   - độ đúng thanh điệu theo từng thanh;
   - độ nhất quán phong cách;
   - tốc độ sinh;
   - khảo sát nghe (MOS, SMOS).

   Định lượng khả năng và giới hạn của chế độ zero-shot trên người chưa gặp, và so sánh với ít nhất một hệ thống công khai
   trên cùng tập kiểm tra.

5. **Sản phẩm.** Đóng gói mô hình thành ứng dụng web cho phép:
   - nhập văn bản, kể cả số và ngày tháng;
   - chọn phong cách rồi chọn giọng, và đọc được văn bản dài;
   - tải audio mẫu lên để đọc bằng giọng mới;
   - đánh dấu chỗ ngắt, đoạn đọc nhanh hoặc chậm, và từ cần nhấn;
   - nghe và tải kết quả.

**Câu hỏi nghiên cứu.** Các mục tiêu trên gắn với năm câu hỏi:

- **RQ1.** Mỗi sửa đổi sửa được lỗi nào, và bao nhiêu, so với Matcha-TTS gốc trên cùng dữ liệu, ở cả hai chế độ? Lời nói
  sinh ra bị ngắn đi là do sai lệch có hệ thống của bộ độ dài tất định, hay do mô hình không biểu diễn được biến thiên của độ
  dài?
- **RQ2.** Khi mô hình tái tạo những cách đọc có biến thiên cao độ lớn, thanh điệu có được giữ đúng không? Mức sai khác nhau
  thế nào theo thanh, theo giọng, theo phong cách và theo chế độ?
- **RQ3.** Khác biệt đo được giữa các phong cách phản ánh cách đọc thật (nhịp, ngắt nghỉ, ngữ điệu), hay chỉ phản ánh giới
  tính và kênh thu? Phong cách nằm ở ID đã học, hay đi theo audio mẫu?
- **RQ4.** Chọn giọng và zero-shot khác nhau thế nào?
  - Với giọng đã học: dùng ID, audio mẫu hay cả hai thì giữ âm sắc, độ rõ và phong cách tốt hơn?
  - Với giọng mới: cần bao nhiêu phút dữ liệu tinh chỉnh để vượt zero-shot từ 3 giây audio mẫu, và các giọng cũ có bị ảnh
    hưởng không?
- **RQ5.** Quy trình dữ liệu giữ lại được gì của nguồn gốc (nội dung, khoảng ngừng)? Các bước lọc có loại dữ liệu của một số
  giọng hay phong cách nhiều hơn các giọng khác không?

## 1.4. Đối tượng nghiên cứu

- **Mô hình âm học Matcha-TTS [1]**: mô hình không tự hồi quy, huấn luyện bằng flow matching với đường đi vận chuyển tối
  ưu [3]. Đề tài nghiên cứu mô hình này cùng các phần mở rộng:
  - nhận thông tin giọng theo hai đường, ID của giọng và audio mẫu, theo cách làm của P-Flow [16];
  - bộ dự đoán độ dài xác suất [5];
  - đưa thông tin giọng vào mọi khối của bộ giải mã;
  - classifier-free guidance [19] khi sinh.
- **Vocoder HiFi-GAN [4]**, khâu chuyển mel-spectrogram thành sóng âm.
- **Dữ liệu tiếng nói tiếng Việt**, gồm hai phần:
  - PhoAudiobook [11], bộ dữ liệu sách nói công khai của nhiều người đọc, dùng để huấn luyện mô hình nền;
  - dữ liệu do đề tài tự dựng từ sách nói, bản tin và podcast trên YouTube, dùng cho các giọng mục tiêu.
- **Quy trình dựng dữ liệu TTS từ nguồn thực tế**: tách nhạc nền [20], nhận dạng tiếng nói [21], [6], gán người nói bằng
  embedding giọng [8], đối chiếu hai mô hình nhận dạng, chuẩn hóa văn bản và phiên âm.
- **Các yếu tố tạo nên cách đọc tiếng Việt**: thanh điệu, ngữ điệu, nhịp và khoảng ngừng. Đây là những yếu tố phân biệt
  phong cách đọc của từng người, và cũng là những yếu tố mô hình dễ làm sai.
- **Phương pháp đánh giá TTS**: độ dễ hiểu, độ giống giọng, độ đúng thanh điệu, nhịp và khoảng ngừng, độ nhất quán phong
  cách, độ tự nhiên và tốc độ sinh.

## 1.5. Phạm vi nghiên cứu

**Trong phạm vi:**

- **Ngôn ngữ.** Tiếng Việt. Văn bản được phiên âm theo giọng Bắc bằng eSpeak NG [33] (mục 3.4). Âm thanh dùng tần số lấy mẫu
  22 050 Hz, cùng cấu hình mel-spectrogram với vocoder HiFi-GAN huấn luyện sẵn (mục 2.1.2).
- **Phong cách.** Phong cách là nhãn của một nhóm giọng. Mô hình không nhận nhãn phong cách; mỗi giọng mang sẵn cách đọc của
  người đọc gốc (mục 3.1).
  - Phần chính là các phong cách theo cách đọc: sách nói, tin tức, podcast.
  - Giọng địa phương là phần phụ: một đến hai giọng để minh họa trên ứng dụng.
- **Chế độ sinh.** Một mô hình phục vụ hai chế độ: chọn giọng theo ID (chế độ chính) và zero-shot từ khoảng 3 giây audio mẫu
  (chế độ mở rộng). Giọng mới có dữ liệu được thêm bằng tinh chỉnh ngắn, không huấn luyện lại từ đầu.
- **Phần cứng.** Huấn luyện trên GPU. Sinh tiếng nói và ứng dụng web chạy được trên máy chỉ có CPU.
- **Đánh giá.** Mọi cấu hình được so trên cùng một tập kiểm tra cố định, không trùng với dữ liệu huấn luyện, bằng cả đo khách
  quan lẫn khảo sát nghe.
- **Sản phẩm.** Ứng dụng web dùng thử, với các chức năng nêu ở mục tiêu 5 (mục 1.3).

**Ngoài phạm vi:**

- Điều khiển cảm xúc chi tiết, và tổng hợp theo luồng thời gian thực (streaming).
- Ghép tự do âm sắc của người này với cách đọc của người khác.
- Giọng địa phương phủ nhiều tỉnh, và tự chuyển văn bản phổ thông sang từ ngữ địa phương.
- Từ điển phát âm viết tay cho từ nước ngoài. Cách đọc các từ này, nếu có, do mô hình học từ dữ liệu; câu có từ nước ngoài
  không dùng để đo (mục 3.4.3).

---

### Tài liệu trích trong chương 1

[1] S. Mehta, R. Tu, J. Beskow, É. Székely, and G. E. Henter, "Matcha-TTS: A fast TTS architecture with conditional flow
matching," in _Proc. IEEE ICASSP_, 2024, pp. 11341–11345.

[3] Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, and M. Le, "Flow matching for generative modeling," in _Proc. ICLR_, 2023.

[4] J. Kong, J. Kim, and J. Bae, "HiFi-GAN: Generative adversarial networks for efficient and high fidelity speech
synthesis," in _Proc. NeurIPS_, vol. 33, 2020, pp. 17022–17033.

[5] S. Mehta, H. Lameris, R. Punmiya, J. Beskow, É. Székely, and G. E. Henter, "Should you use a probabilistic duration
model in TTS? Probably! Especially for spontaneous speech," in _Proc. Interspeech_, 2024. https://arxiv.org/abs/2406.05401

[6] T.-T. Le, L. T. Nguyen, and D. Q. Nguyen, "PhoWhisper: Automatic speech recognition for Vietnamese," in _Proc. ICLR
Tiny Papers Track_, 2024.

[8] B. Desplanques, J. Thienpondt, and K. Demuynck, "ECAPA-TDNN: Emphasized channel attention, propagation and aggregation
in TDNN based speaker verification," in _Proc. Interspeech_, 2020, pp. 3830–3834.

[11] T. Vu, L. T. Nguyen, and D. Q. Nguyen, "Zero-shot text-to-speech for Vietnamese," in _Proc. 63rd Annu. Meeting Assoc. Comput. Linguistics (Vol. 2: Short Papers)_, Vienna, Austria, 2025, pp. 1042–1049.

[12] capleaf, "viXTTS," Hugging Face. https://huggingface.co/capleaf/viXTTS

[13] Y. Chen et al., "F5-TTS: A fairytaler that fakes fluent and faithful speech with flow matching," arXiv:2410.06885, 2024.

[14] "F5-TTS-Vietnamese," GitHub. https://github.com/nguyenthienhy/F5-TTS-Vietnamese

[15] E. Casanova et al., "XTTS: A massively multilingual zero-shot text-to-speech model," in _Proc. Interspeech_, 2024.

[16] S. Kim et al., "P-Flow: A fast and data-efficient zero-shot TTS through speech prompting," in _Proc. NeurIPS_, 2023.

[17] C. Wang et al., "Neural codec language models are zero-shot text to speech synthesizers," arXiv:2301.02111, 2023.

[18] Li et al., "Time-layer adaptive alignment for speaker similarity in flow-matching based zero-shot TTS,"
arXiv:2511.09995, 2025.

[19] J. Ho and T. Salimans, "Classifier-free diffusion guidance," arXiv:2207.12598, 2022.

[20] S. Rouard, F. Massa, and A. Défossez, "Hybrid transformers for music source separation," in _Proc. IEEE ICASSP_, 2023.

[21] A. Radford et al., "Robust speech recognition via large-scale weak supervision," in _Proc. ICML_, 2023.

[33] eSpeak NG, "eSpeak NG text-to-speech," GitHub. https://github.com/espeak-ng/espeak-ng
