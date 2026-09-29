#pragma once

#include <adptsysc/common.hh>
#include <adptsysc/arch.hh>
#include <adptsysc/config.hh>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>
#include <sys/stat.h>
#include <complex>

namespace adptsysc {

// Forward declarations
template <typename E> class  OutputFile;
template <typename E> struct Context;

class MappedFile;

template <typename E>
class Out {
 public:
  Out(Context<E> &ctx) {}

  template <typename T>
  Out& operator<<(T&& val) {
    out << std::forward<T>(val);
    return *this;
  }

 private:
  std::osyncstream out{std::cout};
};

template <typename E>
class Fatal {
 public:
  Fatal(Context<E> &ctx);

  [[noreturn]] ~Fatal();

  template <typename T>
  Fatal& operator<<(T&& val) {
    out << std::forward<T>(val);
    return *this;
  }

 private:
  std::osyncstream out{std::cerr};
};

template <typename E>
class Error {
 public:
  Error(Context<E> &ctx);

  template <typename T>
  Error& operator<<(T&& val) {
    out << std::forward<T>(val);
    return *this;
  }

 private:
  std::osyncstream out{std::cerr};
};

template <typename E>
class Warn {
 public:
  Warn(Context<E> &ctx);

  template <typename T>
  Warn& operator<<(T&& val) {
    if (out)
      *out << std::forward<T>(val);
    return *this;
  }

 private:
  std::optional<std::osyncstream> out;
};

// Context holds design parameters and runtime state
template <typename E>
struct Context {
  Context() {}

  struct Args {
    // ------------------------------------------------------------
    // Diagnostics
    // ------------------------------------------------------------
    bool color_diagnostics = true;
    bool suppress_warnings = false;
    bool fatal_warnings = false;
    bool verbose = true;

    // ------------------------------------------------------------
    // Execution control
    // ------------------------------------------------------------
    bool quick_exit = true;
    bool noinhibit_exec = false;

    // ------------------------------------------------------------
    // Simulation / testbench control
    // ------------------------------------------------------------
    bool run_testbench = false;

    // Runtime transform mode for FFT-like models.
    // false: FFT mode
    // true : IFFT mode
    bool compute_ifft = false;

    // ------------------------------------------------------------
    // Numeric / algorithm options
    // ------------------------------------------------------------
    bool fixedpoint_eval = false;
    double fixedpoint_tol = 1e-2;

    // ------------------------------------------------------------
    // Debug / trace output
    // ------------------------------------------------------------

    // --trace writes .trace (human), .mem (one signal/file), and .csv (plotting).
    bool trace = false;
    // --load-trace DIR compares the generated .mem files against DIR.
    std::string load_trace;
    // --waveform is reserved for cycle-model VCD capture.
    bool waveform = false;

    // ------------------------------------------------------------
    // File/path options
    // ------------------------------------------------------------
    std::string directory;
    std::string chroot;
    std::string rpaths;

    std::string input;
    std::string load_tap_json;
    std::string output;

    bool out_shared = false;

    // ------------------------------------------------------------
    // Target / architecture selection
    // ------------------------------------------------------------
    std::string filter_type = "LMSArch";
    std::string_view emulation;

    // ------------------------------------------------------------
    // Memory timing model
    // ------------------------------------------------------------
    int mem_rddly_cycls = 1;  // cycles of RAM read latency
    int mem_wrdly_cycls = 1;  // cycles of RAM write latency

    // ------------------------------------------------------------
    // Misc
    // ------------------------------------------------------------
    int filler = -1;  // -1 = no filler
  } arg;

  void checkpoint() {
    if (has_error) {
      _exit(1);
    }
  }

  // Fully-expanded command line args
  std::vector<std::string_view> cmdline_args;
  std::vector<std::unique_ptr<MappedFile>> mf_pool;
  std::vector<std::unique_ptr<u8[]>> string_pool;
  bool has_error = false;

  // Output buffer
  std::unique_ptr<OutputFile<E>> output_file;
  u8* buf = nullptr;
  bool overwrite_output_file = true;

  void reset() {}
};

class MappedFile {
 public:
  ~MappedFile() { 
    unmap();
    close_fd();
  }

  void unmap() {
    if (owns_mapping && data != nullptr && size > 0) {
      munmap(data, size);
    }
    data = nullptr;
    size = 0;
  }

  void close_fd() {
    if (fd != -1) {
      close(fd);
      fd = -1;
    }
  }

  void reopen_fd(const std::string& path) {
    close_fd();
    fd = open(path.c_str(), O_RDONLY);
    if (fd == -1) {
      std::cerr << "Failed to reopen file: " << path << "\n";
    }
  }

  template <typename E>
  MappedFile* slice(Context<E>& ctx, std::string name, 
                    std::size_t start, std::size_t sz) {
   if (start > size || sz > size - start)
    return nullptr;
    MappedFile* mf = new MappedFile;
    mf->name = std::move(name);
    mf->data = data + start;
    mf->size = sz;
    mf->fd = -1;
    mf->owns_mapping = false;
    mf->given_fullpath = given_fullpath;
    ctx.mf_pool.emplace_back(mf);
    return mf;
  }

  std::string_view get_contents() { 
    return std::string_view((char*)data, size); 
  }

  std::size_t get_offset() const {
    return 0;
  }

  std::string get_identifier() const {
    return name;
  }

  std::string name;
  uint8_t* data = nullptr;
  std::size_t size = 0;
  bool given_fullpath = true;
  int fd = -1;
  bool owns_mapping = true;
};

MappedFile* open_file_impl(const std::string& path, std::string& error);

template <typename E>
MappedFile *open_file(Context<E> &ctx, std::string path) {
  if (path.starts_with('/') && !ctx.arg.chroot.empty())
    path = ctx.arg.chroot + "/" + path_clean(path);

  std::string error;
  MappedFile *mf = open_file_impl(path, error);
  if (!error.empty())
    Fatal(ctx) << error;

  if (mf)
    ctx.mf_pool.emplace_back(mf);
  return mf;
}

template <typename E>
MappedFile *must_open_file(Context<E> &ctx, std::string path) {
  MappedFile *mf = open_file(ctx, path);
  if (!mf)
    Fatal(ctx) << "cannot open " << path << ": " << errno_string();
  return mf;
}

template <typename E>
class OutputFile {
public:
  // Creates parent directories automatically; all exports use this one entry point.
  static std::unique_ptr<OutputFile<E>>
  open(Context<E>& ctx, const fs::path& path, i64 filesize = 1 << 20, mode_t perm = 0666);

  explicit OutputFile(std::string path_, i64 fsize, mode_t perm_)
      : path(std::move(path_)),
        filesize(std::max<i64>(0, fsize)),
        perm(perm_) {
    if (filesize > 0) {
      storage = std::make_unique<u8[]>(static_cast<std::size_t>(filesize));
      buf = storage.get();
    }
  }

  ~OutputFile() = default;

  OutputFile(const OutputFile&) = delete;
  OutputFile& operator=(const OutputFile&) = delete;

  void close(Context<E>& ctx) {
    if (closed) return;
    FILE* fp = nullptr;

    if (path == "-") {
      fp = stdout;
    } else {
      int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, perm);
      if (fd == -1) {
        Fatal(ctx) << "cannot open " << path << ": " << errno_string();
      }

      fp = fdopen(fd, "wb");
      if (!fp) {
        ::close(fd);
        Fatal(ctx) << "fdopen failed for " << path << ": " << errno_string();
      }
    }

    const i64 nwrite = std::max<i64>(0, std::min(used_size, filesize));

    if (buf && nwrite > 0 && fwrite(buf, 1, static_cast<std::size_t>(nwrite), fp) !=
                                 static_cast<std::size_t>(nwrite)) {
      Fatal(ctx) << "cannot write " << path << ": " << errno_string();
    }

    if (!buf2.empty() && fwrite(buf2.data(), 1, buf2.size(), fp) != buf2.size()) {
      Fatal(ctx) << "cannot write " << path << ": " << errno_string();
    }

    if (fp != stdout) {
      if (fclose(fp) != 0) Fatal(ctx) << "cannot close " << path << ": " << errno_string();
    } else {
      fflush(fp);
    }
    closed = true;
  }

  void set_used_size(i64 n) {
    used_size = std::max<i64>(0, std::min(n, filesize));
  }

  i64 size() const {
    return used_size + static_cast<i64>(buf2.size());
  }

  bool empty() const {
    return size() == 0;
  }

  void clear() {
    used_size = 0;
    buf2.clear();

    if (buf && filesize > 0) {
      buf[0] = 0;
    }
  }

  void write_bytes(const void* data, std::size_t n) {
    if (!data || n == 0) {
      return;
    }

    const auto* p = reinterpret_cast<const u8*>(data);

    if (buf2.empty() && buf && n <= static_cast<std::size_t>(filesize - used_size)) {
      std::memcpy(buf + used_size, p, n);
      used_size += static_cast<i64>(n);
      return;
    }

    buf2.insert(buf2.end(), p, p + n);
  }

  void write_u8(u8 x) {
    write_bytes(&x, sizeof(x));
  }

  void write_text(std::string_view s) {
    write_bytes(s.data(), s.size());
  }

  void write_char(char c) {
    write_bytes(&c, 1);
  }

  void write_line(std::string_view s) {
    write_text(s);
    write_char('\n');
  }

  void write_kvstr(std::string_view key, std::string_view value) {
    write_text(key);
    write_char('=');
    write_line(value);
  }

  u8* buf = nullptr;
  std::vector<u8> buf2;
  std::string path;
  i64 filesize = 0;
  i64 used_size = 0;

private:
  std::unique_ptr<u8[]> storage;
  mode_t perm = 0777;
  bool closed = false;
};


template <typename E>
std::string_view 
save_string(Context<E> &ctx, const std::string &str) {
  u8 *buf = new u8[str.size() + 1];
  memcpy(buf, str.data(), str.size());
  buf[str.size()] = '\0';
  ctx.string_pool.emplace_back(buf);
  return {(char *)buf, str.size()};
}

template <typename E> 
std::vector<std::string_view> 
expand_response_files(Context<E>& ctx, char** argv);

template <typename E> 
std::vector<std::string> 
parse_nonpositional_args(Context<E>& ctx);

template <typename E>
int redo_main(std::string_view target, int argc, char **argv);

template <typename E>
int adptsysc_main(int argc, char **argv);
}  // namespace adptsysc
