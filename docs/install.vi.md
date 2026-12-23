# Cài đặt và sử dụng NoosCompute

[English](install.md) · [Về README](../README.vi.md)

NoosCompute chạy trên Linux và trên Windows 10, 11 mà không cần WSL. Cần khoảng 5 GB ổ đĩa.
Máy bạn không cần có GPU: GPU đến từ Kaggle, Colab hoặc máy thuê.

## 1. Cài công cụ

Cần có Git, [Node.js](https://nodejs.org) 22 trở lên, [uv](https://docs.astral.sh/uv/) và
[Rust](https://rustup.rs) kèm trình biên dịch C. Có sẵn cái nào thì bỏ qua cái đó. uv tự tải Python.

### Linux (Ubuntu, Debian)

    sudo apt update && sudo apt install -y git curl build-essential python3 openssh-client
    curl -LsSf https://astral.sh/uv/install.sh | sh
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
    curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash

Mở terminal mới, rồi chạy:

    nvm install 24

### Windows (PowerShell)

    winget install --id Git.Git -e
    winget install --id OpenJS.NodeJS.LTS -e
    winget install --id astral-sh.uv -e
    winget install --id Rustlang.Rustup -e
    winget install --id BrechtSanders.WinLibs.POSIX.UCRT -e

Mở cửa sổ PowerShell mới, rồi chọn bản Rust dùng trình biên dịch này:

    rustup default stable-x86_64-pc-windows-gnu

Nếu đã có Visual Studio C++ Build Tools, bỏ qua dòng `winget` cuối và dòng `rustup`.

## 2. Cài NoosCompute

### Linux

    git clone https://github.com/Noosforge-Laboratory/nooscompute
    cd nooscompute
    scripts/setup.sh

### Windows

    git clone https://github.com/Noosforge-Laboratory/nooscompute
    cd nooscompute
    powershell -ExecutionPolicy Bypass -File scripts\setup.ps1

Lần đầu mất 5 đến 15 phút và kết thúc bằng dòng `Done. Start with: noos`. Nếu máy báo không tìm thấy lệnh
`noos`, thêm `~/.local/bin` (Windows: `%USERPROFILE%\.local\bin`) vào PATH rồi mở terminal mới.

## 3. Khởi động

    noos

Lệnh này chạy NoosCompute ở chế độ nền và mở dashboard. Bạn có thể đóng terminal.

| Lệnh | Tác dụng |
|---|---|
| `noos` | khởi động và mở dashboard |
| `noos status` | xem những gì đang chạy |
| `noos chat` | trò chuyện với mô hình trong terminal |
| `noos models` | các mô hình có thể trò chuyện |
| `noos logs` | nhật ký của controller |
| `noos restart` | dừng rồi khởi động lại |
| `noos stop` | dừng tất cả và giải phóng GPU |

## 4. Dùng thử, không cần tài khoản

1. Ở trang **GPUs**, bấm **Use** cạnh "This computer".
2. Ở trang **Jupyter**, khởi động JupyterLab và mở link của nó.
3. Tạo notebook với kernel **NoosCompute GPU** rồi chạy một cell.

Cell chạy ngay trên máy bạn. Cách này để làm quen; muốn nhanh thì kết nối GPU.

## 5. Dùng GPU của Kaggle

### Notebook và trò chuyện

1. Trên kaggle.com, mở một notebook, chọn Settings > Accelerator > GPU T4 x2 và khởi động phiên.
2. Chọn Run > Kaggle Jupyter Server rồi chép "VSCode Compatible URL". Link này có giá trị như mật khẩu.
3. Dán vào trang **Connect**. Bật Internet trong phiên Kaggle nếu muốn trò chuyện.
4. Ở trang **GPUs**, bấm **Use** cạnh Kaggle. Từ giờ cell của notebook chạy ở đó.
5. Ở trang **Chat**, chọn mô hình và nhắn. Tin đầu tiên phải chờ tải mô hình.

Các lệnh hữu ích trong notebook:

    %noos status                    # GPU, thư mục đồng bộ và lần lưu gần nhất
    %noos sync .                    # giữ thư mục này giống nhau ở hai bên
    %noos run --strategy ddp train.py
    %noos save                      # lưu các biến ngay
    %noos help

### Tác vụ huấn luyện trên hai GPU

Đăng nhập một lần, trong thư mục nooscompute:

    .venv-kaggle/bin/kaggle auth login            # Linux
    .venv-kaggle\Scripts\kaggle auth login        # Windows

Cài gói Python vào môi trường bạn dùng để chạy script, ví dụ môi trường có sẵn:

    uv pip install --python .venv-ml/bin/python ./python                  # Linux
    uv pip install --python .venv-ml\Scripts\python.exe .\python          # Windows

Lưu đoạn sau thành `job.py` và chạy bằng Python đó, trong lúc NoosCompute đang chạy:

    from nooscompute import Compute

    compute = Compute().connect()
    job = compute.submit("examples/train_ddp.py", strategy="ddp", provider="kaggle", mixed_precision="fp16")
    job.start()
    job.wait()
    print(job.logs())
    job.download("model.pt")

Muốn thử script trên máy mình trước, dùng `provider="local_cpu"` và bỏ `mixed_precision`.
[README](../README.vi.md) giải thích các chiến lược, Colab và máy thuê.

## Cập nhật

    noos stop
    git pull
    scripts/setup.sh                                               # Linux
    powershell -ExecutionPolicy Bypass -File scripts\setup.ps1     # Windows
    noos

Trên Windows bắt buộc phải `noos stop` trước, vì không thay được chương trình đang chạy.

## Gỡ bỏ

Chạy `noos stop`, rồi xóa thư mục `nooscompute`, `~/.local/bin/noos` (Windows: `noos.cmd`),
`~/.config/nooscompute` (cài đặt và token) và `~/.local/share/nooscompute` (tác vụ và notebook đã lưu).

## Xử lý sự cố

| Bạn thấy | Cách xử lý |
|---|---|
| Thiếu `uv`, `npm` hoặc `cargo` | cài lại theo bước 1 và mở terminal mới |
| Không tìm thấy `noos` | thêm `~/.local/bin` vào PATH và mở terminal mới |
| Cổng 8765 đang bị chương trình khác dùng | đổi cổng: `NOOS_PORT=8770 noos` (PowerShell: `$env:NOOS_PORT=8770; noos`) |
| Windows: `linking with x86_64-w64-mingw32-gcc failed` | build bằng `scripts\setup.ps1`, đừng chạy riêng `cargo`. Script xử lý được tên người dùng có dấu cách |
| Windows: `link.exe not found` | chạy `rustup default stable-x86_64-pc-windows-gnu` |
| Windows: `Access is denied` khi build | chạy `noos stop` trước |
| Windows: nút dừng không ngắt được cell đang chạy trên máy này | Python trên Windows chạy xong lệnh `time.sleep()` hoặc hàm thư viện dài rồi mới dừng |
| Link Kaggle không dùng được nữa | phiên đã kết thúc; mở phiên mới và dán link mới ở trang Connect |
| Lỗi khác | `noos logs` |
