#pragma once
#include <atomic>
#include <condition_variable>
#include <functional>
#include <future>
#include <queue>
#include <thread>
#include <vector>

namespace acmmp::detail {
class ThreadPool {
  std::vector<std::thread> workers_;
  std::queue<std::function<void()>> work_;
  std::mutex lock_;
  std::condition_variable ready_;
  bool stop_ = false;
  void Stop() {
    {
      std::lock_guard<std::mutex> l(lock_);
      stop_ = true;
    }
    ready_.notify_all();
    for (auto& t : workers_) t.join();
  }

 public:
  explicit ThreadPool(int count) {
    try {
      for (int i = 0; i < count; ++i)
        workers_.emplace_back([this] {
          for (;;) {
            std::unique_lock<std::mutex> l(lock_);
            ready_.wait(l, [this] { return stop_ || !work_.empty(); });
            if (work_.empty()) return;
            auto f = std::move(work_.front());
            work_.pop();
            l.unlock();
            f();
          }
        });
    } catch (...) {
      Stop();
      throw;
    }
  }
  ~ThreadPool() { Stop(); }
  template <class F>
  auto Submit(F f) {
    auto task = std::make_shared<std::packaged_task<decltype(f())()>>(std::move(f));
    auto result = task->get_future();
    {
      std::lock_guard<std::mutex> l(lock_);
      work_.push([task] { (*task)(); });
    }
    ready_.notify_one();
    return result;
  }
  template <class F>
  void For(int n, F f) {
    std::vector<std::future<void>> events;
    events.reserve(workers_.size());
    std::atomic<int> index{0};
    try {
      for (size_t i = 0; i < workers_.size(); ++i)
        events.push_back(Submit([&] {
          for (int j = index++; j < n; j = index++) f(j);
        }));
      for (auto& e : events) e.get();
    } catch (...) {
      for (auto& e : events)
        if (e.valid()) e.wait();
      throw;
    }
  }
};
}  // namespace acmmp::detail
