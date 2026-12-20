# Clean12 · Demucs trước mọi bước lọc

Đang dùng Clean12 cũ trên máy thuê thì dừng tiến trình đó bằng Ctrl+C trước khi chạy bản mới. Giữ nguyên thư mục cũ để tận dụng môi trường Python. Tải ZIP mới lên thư mục nhà, chạy trong tmux.

```bash
cd ~
unzip -q MatchaVN_DemucsFirst.zip
cd Clean12First
export CLEAN12_PYTHON="$HOME/Clean12/.venv-cu128/bin/python"
bash go.sh pilot
bash go.sh run --online --push --parquet
```

Chỉ thêm --online nếu có quyền sử dụng nguồn bổ sung. Trên máy hoàn toàn mới, bỏ dòng export nếu chưa có Python của phiên bản cũ. Chương trình mặc định --demucs always, không cho tắt. Session first1 tách biệt với v1. Bắt đầu lại từ ID 7, không dùng checkpoint đã lọc trước Demucs. Các bản ghi bổ sung cũ chỉ có trong checkpoint v1 sẽ không tự chuyển sang. Cần cấp lại file extra/ và refs/ nếu có, hoặc thu thập lại từ nguồn được phép. Bản này tốn thời gian hơn vì tách bắt buộc và nhận dạng lại. Từ lần chạy thứ hai với cùng bản này, dùng lại lệnh run để resume.

# MatchaVN Clean12

Gói lọc dữ liệu tiếng Việt để fine-tune nhiều giọng theo phong cách. Chạy trên Linux x86-64. Nguồn mặc định là [thanhtai111/MatchaTTS-Vietnamese](https://huggingface.co/datasets/thanhtai111/MatchaTTS-Vietnamese). Đích mặc định là Dataset **Private** `thanhtai111/MatchaVN-Clean12`. Chương trình từ chối ghi vào kho gốc hoặc đích công khai.

**Giới hạn cần biết trước khi thuê GPU.** Chỉ công nhận một giọng khi có ít nhất 3.600 giây train sau lọc và 5 đoạn validation từ nguồn tách biệt. Chỉ xuất phong cách có đủ hai ID đạt tiêu chí. Không nhân bản giọng hay lấy phút thừa của người này bù cho người khác. `complete=true` nghĩa là đủ 6 cặp qua bộ lọc tự động. Nghe kiểm vẫn cần thiết để xác nhận đúng người, đúng phong cách, đúng lời và không còn nhạc hay tiếng người khác.

## 1. Chọn máy và chạy

Gợi ý một RTX 3090 hoặc 4090 24 GB, RAM 32 GB trở lên, 6–8 vCPU, SSD trống 100 GB, mạng ổn định, Ubuntu 22.04/24.04 hoặc image PyTorch có driver NVIDIA. Nên dùng thư mục trên ổ có đủ dung lượng cho cả cache mô hình. Chỉ cần một GPU. Khi `nvidia-smi` lỗi, kiểm tra máy thuê trước khi cài. Môi trường Python riêng dùng torch và torchaudio 2.8.0 cu128. Tập lệnh dùng uv và tự tìm Python 3.12 hoặc 3.11.

1. Chấp nhận điều kiện của [vinai/PhoWhisper-large](https://huggingface.co/vinai/PhoWhisper-large) bằng tài khoản sẽ chạy. Có thể dùng lại quyền đã có ở pipeline cũ.
2. Chuẩn bị [HF token](https://huggingface.co/settings/tokens) được đọc các model, dataset nguồn và ghi vào Dataset đích. Với token giới hạn từng repo, nên [tạo Dataset Private](https://huggingface.co/new-dataset) trước, tên `MatchaVN-Clean12`, thêm README nếu kho chưa có nhánh main. Nếu được phép tạo repo, `--push` tự tạo khi chưa tồn tại. Không gửi token trong chat, không dán vào lệnh hoặc ZIP. Dùng secret HF_TOKEN của dịch vụ thuê máy hoặc nhập ẩn khi được hỏi.
3. Chép ZIP vào máy thuê qua nút Upload của JupyterLab, SFTP hoặc SCP. Trong terminal, vào thư mục chứa ZIP. Các lệnh cài hệ thống dưới đây dành cho tài khoản root.

```bash
apt-get update && apt-get install -y python3 python3-pip ffmpeg curl unzip tmux ca-certificates
nvidia-smi
unzip -q MatchaVN_DemucsFirst.zip
cd Clean12First
tmux new -s clean12
```

Trong tmux, nếu được phép dùng các nguồn bổ sung trong `sources.csv`, chạy một lệnh sau. Mặc định đã kiểm tra cấu hình hai mô hình ASR khi bật tải thêm. Khi thấy dòng nhập token, dán rồi nhấn Enter.

```bash
bash go.sh run --online --push
```

Để thoát tmux nhưng vẫn xử lý, nhấn Ctrl+B rồi D. Quay lại bằng `tmux attach -t clean12`. Theo dõi GPU ở terminal khác bằng `watch -n 2 nvidia-smi`. Có thể dừng bằng Ctrl+C và chạy lại. Tập lệnh không tự hủy máy thuê. Nhớ dừng tính phí tại nhà cung cấp khi đã kiểm tra bản lưu.

### Chạy thử hoặc giới hạn nguồn

| Mục đích | Lệnh |
|---|---|
| Xem dung lượng và số phút train gốc, không cần GPU | `bash go.sh plan` |
| Kiểm tra truy cập cấu hình hai ASR và đọc mục lục nguồn, không cần GPU | `bash go.sh doctor` |
| Thử 24 đoạn gốc của 13 và 17 trên GPU, không ghi Hub | `bash go.sh pilot` |
| Thử trên CPU khi chưa thuê máy | `bash go.sh pilot --device cpu` |
| Lọc kho gốc và tệp cá nhân, không tìm thêm trên mạng, tự lưu lên Hub | `bash go.sh run --push` |
| Chỉ cho phép lấy thêm hai giọng podcast | `bash go.sh run --push --online --online-ids 7 8` |
| Giới hạn lần đầu mỗi ID tối đa 2 tập, mỗi tập 15 phút đầu | `bash go.sh run --online --push --max-items 2 --window 15` |
| Tìm thêm đến 2 giờ train mỗi người khi nguồn đủ | `bash go.sh run --online --push --goal 120` |
| Cần cả Parquet và mã thoát 3 nếu thiếu cặp | `bash go.sh run --online --push --parquet --require-complete` |

`plan` và `pilot` đọc Hub. `pilot` chạy Demucs và hai ASR trên mẫu. Cần quyền PhoWhisper kể cả khi không tải thêm nguồn ngoài. `doctor` kiểm tra các file cấu hình, không xác nhận khả năng tải thành công toàn bộ trọng số hay ghi Hub. Kho nguồn riêng tư cần đặt HF_TOKEN cả khi chạy plan hoặc pilot. Dùng `read -rsp 'HF token ' HF_TOKEN && export HF_TOKEN` rồi `unset HF_TOKEN` khi xong. Gói này không cấp quyền dùng giọng hoặc nội dung của người khác. Chỉ bật tải ngoài cho nguồn có quyền phù hợp. Không có cờ tải thêm thì vẫn dùng Hub cho kho gốc và model.

## 2. Giọng và tiêu chí

Chọn 6 phong cách có cặp giọng sẵn trong kho và có nguồn ứng viên bổ sung. Nếu muốn đổi phong cách, phải đổi cả danh mục và dữ liệu tương ứng. `sources.csv` dùng tra cứu, cấu hình thực thi nằm trong `sources.py`.

| Phong cách | ID chính | Dự phòng thứ nhất | Dự phòng thứ hai |
|---|---|---|---|
| Podcast | 07 Chi Nguyễn, 08 Hieu Nguyen | 31 Giang Ơi | 41 Tun Cảm Ơn |
| Tiên hiệp | 13 Phi Tùng, 14 Tuấn Anh | 32 Trần Vân | 42 Tiến Phong |
| Truyện kinh dị | 15 Nguyễn Huy, 16 Đình Soạn | 33 Duy Ly | 43 Quàng A Tũn |
| Truyện đời sống | 17 Thanh Mai, 18 Tâm An | 34 Kim Thanh | 44 Thanh Huyền |
| Thiền dẫn | 19 Minh Niệm, 20 Sư cô Chân Không | 35 Thành Nam | 45 Giác Minh |
| Hướng dẫn nấu ăn | 25 Vành Khuyên Lê, 26 Cô Ba Bình Dương | 36 Tú Lê Miền Tây | 46 Cô Minh |

`baseline.csv` được đo từ 12 TAR tại commit `76ace33ff16fc3c0d36d6c124e927821d161ec13`. Có 6.539 đoạn cả train lẫn val, tổng train gốc 12,05 giờ. 5.791 đoạn qua bước đối chiếu lời có sẵn. Chỉ 13, 17, 18 còn trên một giờ train ở bước này. Chín người còn lại thiếu tổng cộng khoảng 361 phút train ngay cả trước khi lọc âm thanh. Đây là số liệu đầu vào, không phải kết quả cuối. Muốn dùng đúng bản này, thêm `--revision 76ace33ff16fc3c0d36d6c124e927821d161ec13` vào lệnh.

Quy trình xử lý từng ID như sau.

1. Đọc commit nguồn, kiểm tra gói và SHA-256. Tệp mới được giải mã thành stereo 44.100 Hz. Gói cũ chỉ có những WAV đã cắt trước đó, chưa thể phục hồi nội dung từng bị loại. Tệp hồ sơ giọng trong refs chỉ để so sánh, không phải audio train.
2. Demucs bắt buộc trên tất cả đầu vào train và validation. Chia cửa sổ 8 giây chồng 1 giây để xử lý liên tục với bộ nhớ giới hạn. Chỉ dùng phần vocals, chuyển về mono 22.050 Hz. Tách lỗi thì dừng xử lý, không quay lại bản trộn. Lời hát, tiếng nhiều người và một phần nền vẫn có thể còn trong vocals. Tách bắt buộc cũng có thể gây méo giọng.
3. Nguồn bổ sung dùng Silero VAD để chia câu sau tách, hoặc dùng mốc TSV. Gói cũ giữ ranh giới WAV sẵn có. Nhận dạng lại vocals bằng PhoWhisper-large và Wav2Vec2, trừ đoạn có lời TSV thủ công. Điểm bất đồng tối đa 7% ký tự và 19% âm tiết. Các điểm và văn bản cũ không được dùng làm tiêu chí chấp nhận.
4. Cắt khoảng lặng hai đầu theo phong cách, kiểm tra tiếng nói, khoảng ngắt và DNSMOS trên vocals. Ngưỡng SIG, BAK, OVR lần lượt 3,20, 3,20, 2,85. Trong provenance.jsonl các đoạn xuất phải có demucs_used=true và demucs_decision="always_first".
5. Kiểm tra giọng bằng ECAPA trên đoạn và hai nửa nếu đủ dài. Ưu tiên WAV tham chiếu của bạn. Nếu thiếu, dùng cụm chính của train, yêu cầu ít nhất 55% ủng hộ. Đối chiếu nguồn sau với ba mẫu train đầu tiên có độ tương đồng cao của cùng ID. Cách ly hai ID đạt thời lượng có tâm giọng quá giống nhau. Cụm giọng chính có thể là người giới thiệu hoặc khách mời. Luôn nghe lại.
6. Chỉnh loudness theo nguồn quanh −20 LUFS, giới hạn đỉnh mẫu −1,1 dBFS, lưu WAV mono PCM 16-bit 22.050 Hz. Tìm hash trùng, đoạn có lời gần nhau và tương quan dạng sóng cao. Cách ly cụm trùng khác ID. Loại khỏi validation nếu trùng văn bản chuẩn hóa hoặc hash nguồn với train. Hai lần mã hóa khác nhau của cùng bản ghi vẫn có thể lọt kiểm tra.
7. Dưới mục tiêu, ưu tiên tệp của bạn trong `extra/<ID>/`, rồi mới đến tập mới cùng người nếu bật `--online`. Đoạn bổ sung chưa có nhãn dùng PhoWhisper-large và Wav2Vec2 tiếng Việt. Một bản ghi mới được dành riêng cho validation nếu còn thiếu. Đối với người không có dữ liệu gốc, bản ghi đầu dùng làm train để xác lập giọng. Nên có nhiều tập độc lập. Sau lọc toàn cục mới xét dự phòng cùng phong cách với ID riêng.

Mặc định tìm thêm đến 65 phút để có dự phòng hao hụt. Giới hạn train 180 phút mỗi ID, validation tối đa 40 đoạn. Có thể đổi `--goal` trong 60–180. `--max-items 16` là số tập mạng mới tối đa cho **mỗi ID trong một lần chạy**, không phải tổng cả máy. `--window 45` lấy 45 phút đầu mỗi tệp mới, kể cả tệp cục bộ. Toàn bộ media có thể vẫn phải tải về. `--window 0` lấy cả tệp. Tệp đã chốt sẽ không tự nối phần sau khi đổi window. Muốn đổi cách xử lý tệp cũ, chạy tên mới bằng `--name v2`. Tốc độ và chi phí thực tế phụ thuộc lượng cần tải thêm, ASR, Demucs và băng thông. Không suy thời gian xử lý nguồn mới từ thời gian pilot.

## 3. Bổ sung và nghe kiểm

- Chỉ dùng bản ghi mà bạn có quyền xử lý. Đặt tệp vào đúng ID số, không thêm số 0 ở đầu. Ví dụ `extra/7/tap_01.mp3` và `extra/7/tap_02.wav`. Định dạng hỗ trợ gồm WAV, FLAC, MP3, M4A, AAC, OGG, WEBM, OPUS và MP4. Tệp người dùng được giữ nguyên. Với YouTube lỗi 403, dùng bản ghi hợp lệ có sẵn, podcast RSS hoặc để pipeline xét ứng viên dự phòng. Sau ba lỗi tải liên tiếp của một ID, chương trình chuyển tiếp.
- Nếu có mẫu giọng đã kiểm, đặt 3–5 WAV mono dài 5–12 giây vào `refs/7/` hoặc ID tương ứng. Tránh mẫu lấy từ validation, có nhạc hoặc nhiều người. Nếu không tìm được tâm tin cậy cho giọng gốc, cần bổ sung mẫu tham chiếu hoặc thay người khác. Không gộp giọng mới vào ID cũ. Chép lại cùng bộ refs khi đổi máy, vì mã băm tham chiếu là một phần của khóa checkpoint.
- Khi đã có nhãn thật, tạo tệp cùng tên thêm đuôi `.tsv`, ví dụ `extra/7/tap_01.mp3.tsv`. Dòng tiêu đề gồm `start_s`, `end_s`, `speaker_id`, `text` theo thứ tự, phân cách bằng tab. Mỗi đoạn 2–11 giây, đúng ID, theo thời gian, không chồng lấn. Ô text trống sẽ dùng hai ASR. Nếu điền sẵn thì CER và SER bằng 0 là giá trị giữ chỗ. Xem cờ `cer_measured` trong `provenance.jsonl`.
- Nghe thử bằng cách tải cả thư mục `review/` trong bản xuất, giải nén rồi mở `listen.html`. Không tách trang HTML khỏi `wavs/`. Mẫu tối đa 12 đoạn cho mỗi ứng viên có dữ liệu, gồm cả điểm thấp và cao. Trang `listen.html` ngay thư mục gốc của bản xuất có toàn bộ đoạn của các cặp được chọn.
- Kiểm tra ít nhất đầu, giữa, cuối câu, dấu thanh, số, tên riêng, tiếng vang, nhạc lẫn, tiếng người khác và dấu hiệu giọng bị biến dạng do tách nền. Nếu sai người hoặc bị cắt chữ, nên bỏ đoạn. Khi chỉ sai lời, sửa câu rồi bấm giữ. Bấm **Tải review.json** trước khi chuyển máy. Đặt file này cạnh go.sh. Các quyết định thủ công không tự đồng bộ riêng qua Hub.

```bash
bash go.sh run --push --rebuild --review review.json
bash go.sh run --push --rebuild --review review.json --reviewed-only
```

Lệnh đầu áp dụng các sửa đổi, vẫn giữ đoạn chưa nghe. Lệnh sau chỉ giữ đoạn bạn đã duyệt. Dùng đúng cấu hình của lần chạy cũ, kể cả `--parquet` nếu cần. Đoạn đã bị bộ lọc loại không được phục hồi bằng nút giữ. Mọi lần xuất lại đều tính lại thời lượng, lọc trùng và kiểm tra đủ cặp.

## 4. Tiếp tục khi đổi máy và tải về

- Khi bật `--push`, chương trình lưu từng gói giọng gốc và từng bản ghi mới đã xử lý xong. Mỗi lần ghi kèm `clean12/first1/progress.json`, đối chiếu commit và SHA-256. Đợi dòng **Đã xác minh checkpoint trên Hub** trước khi trả máy nếu muốn giữ nguồn vừa chạy. Dừng giữa một gói thì máy mới xử lý lại gói đang dở. Cache ASR theo lô nằm cục bộ cho đến khi hoàn tất bản ghi.
- Trên máy mới, giải nén cùng ZIP, đặt lại refs và các file bổ sung còn dở nếu có. Chạy đúng lệnh cũ với cùng `--name`, `--dest` và `--push`. Máy mới tải lại checkpoint từ Hub rồi xử lý phần thiếu. Không cần rsync toàn bộ máy. Tệp gốc, refs, trọng số và video đang tải dở không được đưa vào checkpoint. Chạy hai máy cùng ghi một tên phiên có thể gây xung đột. Khi đó dừng một máy rồi chạy lại máy còn lại.
- `--push` là công tắc cho cả đọc lại và ghi checkpoint. Nếu trước đó đã chạy cục bộ, thêm `--push` khi chạy lại trên chính máy đó để đưa checkpoint có sẵn lên Hub. Dùng `--dest tai-khoan/ten-dataset` nếu đổi kho. Dùng `--name v2` để tạo phiên độc lập.
- Chạy lại `--online` có thể lấy tiếp tối đa số tập mới cho mỗi ID thiếu. Khi thay đổi lời TSV hoặc chỉ muốn làm lại một nguồn đã xử lý, dùng tên phiên mới. Chuyển máy giữa chừng không đổi phiên. Tránh thay đổi mã hoặc cấu hình trong lúc chạy.

```bash
bash go.sh status
bash go.sh pull
```

`status` đọc thông tin kho đích và số đoạn trong từng nhóm checkpoint trước khử trùng toàn cục. `pull` tải TAR bản xuất gần nhất, kiểm tra SHA-256, giải nén vào `work/first1/downloads-release/<mã>/`. Nếu chỉ cần lấy bản đã hoàn tất thì không cần GPU. Kiểm tra giá trị `complete` của bản gần nhất trước khi đưa vào train. Bản mới nhất có thể chỉ có báo cáo hoặc một phần các cặp. Các TAR cũ vẫn ở `clean12/first1/releases/`. Hugging Face lưu TAR riêng tư, không tự hiển thị từng WAV trong Dataset Viewer. Parquet nếu có nằm trong TAR sau khi giải nén.

## 5. Đọc kết quả

Kết quả mặc định tại `work/first1/releases/<mã>/`, bản chạy thử trong `work/first1/pilot/<mã>/`. Mỗi nơi có `LATEST.txt` chứa tên thư mục gần nhất. Mở báo cáo ngay trên terminal sau khi chạy toàn bộ bằng các lệnh sau.

```bash
D="work/first1/releases/$(cat work/first1/releases/LATEST.txt)"
cat "$D/report.csv"
python3 -m json.tool "$D/summary.json" | head -60
```

| Tệp | Cách dùng |
|---|---|
| `report.csv` | Mỗi ID có số phút train, số đoạn val, số giây còn thiếu, trạng thái đạt và được chọn. `quality` là điểm xếp hạng nội bộ, không phải phần trăm đúng. |
| `summary.json` | Trạng thái đủ 6 cặp, các ID được chọn, số chỗ còn thiếu, nguyên nhân loại và danh sách lỗi tải. |
| `recordings.csv`, `units.json` | Nguồn theo mã băm và trạng thái từng đơn vị. Với podcast, URL là trang chương trình. Không lưu URL tải tạm có chữ ký. |
| `rejects.csv` | Các đoạn bị loại ở bước làm sạch và lọc chung. Đoạn loại sớm trước ASR hoặc trước bước làm sạch của audio bổ sung được thống kê trên terminal. |
| `review/listen.html` | Nghe nhanh kể cả khi chưa có cặp đạt. |

Khi có ít nhất một cặp đạt, có thêm các đầu ra sau.

- `wavs/<id>/<clip>.wav`, `train.txt` và `val.txt`. Định dạng 3 cột là `wav_path|text|speaker_id`, giữ ID nguồn. Nếu model dùng bảng embedding liên tục, dùng ánh xạ thay vì truyền trực tiếp ID thưa.
- `train_style.txt` và `val_style.txt` dùng `wav_path|text|speaker_index|style_id`, chỉ số liên tục từ 0. `speaker_map.json` và `style_map.json` lưu ánh xạ. Phải khớp với dataloader và checkpoint đang dùng. Chỉ thêm cột style chưa làm một kiến trúc tự điều khiển được phong cách độc lập với giọng.
- `train_balanced.txt` và `train_balanced_style.txt` là tập con cân bằng gần theo giọng ngắn nhất, không lặp dữ liệu. Ngưỡng 60 phút áp dụng cho train đầy đủ. Tập con có thể ngắn hơn vài giây vì lấy trọn đoạn.
- `metadata.csv` phân cách bằng dấu `|`, `summary.csv` phân cách bằng dấu phẩy. `provenance.jsonl` ghi điểm chất lượng, mã nguồn, thông tin tách nền và điểm so giọng. Khi sửa lời bằng tay, điểm ASR là của bản gốc.
- Thêm `--parquet` nếu dùng Python Datasets. Sau khi giải nén, `datasets.load_dataset("đường/dẫn/thư/mục/bản/xuất")` đọc Parquet theo cấu hình trong README của bản xuất.

## 6. Lỗi thường gặp và kiểm chứng

- **Thiếu venv hoặc Python**. Cài python3 và python3-pip để bootstrap uv. Máy chặn GitHub nên cài sẵn Python 3.12 hoặc 3.11 và uv. Nếu tự chuẩn bị môi trường đúng dependencies, đặt `CLEAN12_PYTHON` là đường dẫn tuyệt đối đến Python trong môi trường đó.
- **CUDA OOM**. Chạy lại với `--batch 2`, giảm xuống 1 nếu cần. Kiểm tra xem còn tiến trình khác dùng GPU không. Cảnh báo torchaudio deprecated không đồng nghĩa lỗi xử lý.
- **401 hoặc 403 Hub**. Kiểm tra đúng tài khoản đã chấp nhận điều kiện model, quyền đọc model có giới hạn và quyền ghi Dataset Private. Nếu tải Xet chập chờn, thử `export HF_HUB_DISABLE_XET=1` trước khi chạy lại. Chương trình tự đặt thời gian chờ tải 180 giây.
- **YouTube lỗi 403**. go.sh cố cài Deno 2.5.6 có kiểm checksum trên Linux x86-64 nếu chưa có Deno. Kiểm tra `deno --version` hoặc `.tools/bin/deno --version`. Có thể cập nhật yt-dlp bằng `uv pip install --python .venv-cu128/bin/python -U 'yt-dlp[default]'`. Một số IP máy thuê vẫn bị dịch vụ từ chối. Dùng tệp có quyền xử lý trong extra hoặc xét giọng dự phòng.
- **Dấu tiếng Việt thành gạch dưới**. go.sh đã đặt UTF-8. Dùng terminal hỗ trợ Unicode và kiểm tra thực tế trên `listen.html`. Nếu chữ đã hỏng trong tệp thì cần sửa lời ở nguồn.
- **Không đủ cặp**. Đọc `need_train_s`, `need_val` và `issues`. Nếu thiếu validation, thêm bản ghi độc lập. Nếu thiếu train, thêm tập cùng người hoặc nguồn dự phòng cùng phong cách. Khi cần chặn bước fine-tune tự động, thêm `--require-complete` và chỉ tiếp tục với mã thoát 0. Mã 3 là đã xử lý xong nhưng thiếu cặp. Mã 1 là lỗi.

Chạy `bash go.sh test` để kiểm thử cục bộ bằng CPU. Bộ test có mô phỏng Hub, thử máy thứ hai, kiểm SHA sai, xung đột ghi, ngưỡng đúng một giờ, thay hai ứng viên cùng phong cách, tách validation và xuất WAV/Parquet. Test đối chiếu DNSMOS với ONNX gốc có thể được bỏ qua nếu thiếu trọng số trong cache. Bản này đã chạy CPU trên mẫu WAV thật, thử thêm bản ghi có nhãn TSV và chạy Wav2Vec2 riêng. Chưa chạy đủ bộ bằng GPU, chưa kiểm thử tải PhoWhisper có xác thực hoặc ghi vào tài khoản Hub thật. Số giờ sạch và chi phí cuối cùng chưa thể bảo đảm.

### Mô hình và phần mềm

- [PhoWhisper-large](https://huggingface.co/vinai/PhoWhisper-large), [Wav2Vec2 Vietnamese 250h](https://huggingface.co/nguyenvulebinh/wav2vec2-base-vietnamese-250h), [ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb), [Silero VAD](https://github.com/snakers4/silero-vad).
- [DNSMOS P.835, Microsoft DNS Challenge](https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Phiên bản trong mos.py dùng trọng số ONNX gốc, tính bằng PyTorch trên một cửa sổ 9,01 giây. Đây là ước lượng máy.
- [PyTorch 2.8](https://pytorch.org/get-started/previous-versions/), [Hybrid Demucs](https://docs.pytorch.org/audio/2.8.0/generated/torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS.html), [yt-dlp EJS](https://github.com/yt-dlp/yt-dlp/wiki/EJS). Kiểm tra điều kiện sử dụng của nguồn và từng mô hình cho mục đích dự kiến.
