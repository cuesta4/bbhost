#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vulkan/vulkan.h>

namespace display_pacing {
using Time = std::int64_t;  // steady clock, microseconds
inline Time now() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// One outstanding wait and one replaceable request. A slow compositor must
// neither block the presenter nor leave a backlog of obsolete timestamps.
struct Feedback {
    struct Sample {
        std::uint64_t id = 0;
        Time arrival = 0, submitted = 0, shown = 0;
    };
    PFN_vkWaitForPresentKHR wait = nullptr;
    std::mutex mutex;
    std::condition_variable cv;
    Sample pending, completed;
    bool stopping = false;
    std::thread worker;

    void stop() {
        if (!worker.joinable()) return;
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        cv.notify_one();
        worker.join();
        stopping = false;
        pending = completed = {};
    }
    ~Feedback() { stop(); }

    void start(VkDevice device, VkSwapchainKHR chain) {
        worker = std::thread([this, device, chain] {
            std::unique_lock lock(mutex);
            for (;;) {
                cv.wait(lock, [&] { return stopping || pending.id; });
                if (stopping) return;
                Sample s = pending;
                pending = {};
                lock.unlock();
                const VkResult result = wait(device, chain, s.id, 50'000'000);
                if (result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR) s.shown = now();
                lock.lock();
                completed = s;
            }
        });
    }
    void post(Sample s) {
        {
            std::lock_guard lock(mutex);
            pending = s;
        }
        cv.notify_one();
    }
    Sample take() {
        std::lock_guard lock(mutex);
        Sample s = completed;
        completed = {};
        return s;
    }
};

// All state below belongs to bb-present. The flip's arrival precedes
// acquire, the final copy and the wait for the GPU.
struct Pacer {
    Time interval = 0, refresh = 0, grid = 0, first = 0, last = 0, shown = 0, p95 = 0, boost = 0;
    Time budget = 0, submitted = 0;
    std::array<Time, 64> production{};
    int count = 0, cursor = 0, samples = 0, drain = 0;
    std::uint32_t irregular = 0, coherent = 0, held = 0, backlog = 0;
    bool variable = false, locked = false, scheduled = false;

    // A relative target is a minimum duration. Applying it at a fractional
    // refresh ratio can round every frame up and permanently lower the cap.
    bool whole_refreshes() const {
        if (!refresh) return false;
        const Time multiple = (interval + refresh / 2) / refresh;
        return multiple && std::abs(interval - multiple * refresh) <= interval / 200;
    }

    bool queued() const { return std::popcount(backlog & 15u) >= 2; }
    bool behind() const { return drain || queued(); }
    bool congested(Time acquire) const { return acquire >= interval / 2 || queued(); }

    void arrive(Time at) {
        if (!first) {
            first = last = grid = at;
            return;
        }
        const Time gap = at - last;
        last = at;
        const Time ticks = (gap + interval / 2) / interval;
        irregular = (irregular << 1) | (ticks < 1 || std::abs(gap - ticks * interval) > std::max<Time>(500, interval / 8));
        const Time predicted = grid + ticks * interval;
        grid = !locked && ticks && std::abs(at - predicted) < interval / 4 ? predicted + (at - predicted) / 16 : at;
    }

    Time ready(Time at, Time acquire) {
        const Time limit = interval * 9 / 10;
        // Let FIFO drain immediately, then require four timely frames before
        // adding a relative target again. This also works without present_wait.
        if (!at || at - grid >= limit || congested(acquire)) {
            drain = variable ? 1 : 4;
            boost = 0;
        } else if (drain) {
            --drain;
        }
        // A skipped or timed-out wait gives VRR no completion sample.
        if (variable && drain) return 0;
        const Time cost = at ? std::clamp(at - grid, Time{0}, limit) : limit;
        const Time delay = p95 + 1000 + boost;
        production[cursor] = cost;
        cursor = (cursor + 1) % 64;
        count = std::min(count + 1, 64);
        auto sorted = production;
        auto k = sorted.begin() + count * 95 / 100;
        std::nth_element(sorted.begin(), k, sorted.begin() + count);
        p95 = *k;
        if (variable) {
            // A late GPU frame goes straight through. On the next ready frame,
            // recover phase gradually instead of repaying the delay in one gap.
            if (!submitted) return 0;
            const Time next = submitted + interval;
            const Time step = interval / 64;
            return std::min(grid + limit, std::clamp(grid + delay, next - step, next + step));
        }
        if (delay >= limit) boost = 0;
        // Skip the optional hold when the display is already a frame behind.
        if (scheduled || locked || count <= 16 || delay >= limit || std::popcount(irregular) > 4 || behind())
            return 0;
        boost = cost > delay ? std::min<Time>(boost + 500, 3000) : std::max<Time>(0, boost - 10);
        return at ? grid + delay : 0;
    }

    // A fixed display both holds completed frames and releases them on
    // multiples of its refresh period. A completion alone proves neither.
    Time observe(Feedback::Sample s) {
        const Time gap = s.shown - shown;
        shown = s.shown;
        if (!shown || gap <= 0 || gap > 250000) {
            locked = false;
            samples = 0;
            coherent = held = backlog = 0;
            return 0;
        }
        backlog = (backlog << 1) | (shown - s.submitted >= interval);
        if (!refresh) return 0;
        const Time ticks = (gap + refresh / 2) / refresh;
        coherent = (coherent << 1) | (ticks && std::abs(gap - ticks * refresh) < std::max<Time>(300, refresh / 25));
        held = (held << 1) | (shown - s.submitted > 1000);
        samples = std::min(32, samples + 1);
        if (variable || !whole_refreshes()) return 0;
        if (!locked && samples >= 16 && std::popcount(coherent) * 4 >= 3 * samples && std::popcount(held) * 3 >= samples) {
            locked = true;
            budget = refresh / 2;
        }
        if (samples == 32 && (std::popcount(coherent) < 16 || std::popcount(held) < 4)) locked = false;
        const Time target = p95 + 1500;
        if (!locked || behind() || target >= interval * 9 / 10 || std::popcount(irregular) > 4) return 0;
        Time error = (shown - s.arrival - target) % refresh;
        if (error > refresh / 2) error -= refresh;
        if (error < -refresh / 2) error += refresh;
        // Allow initial alignment, then at most 0.5% clock drift on average.
        budget = std::min(refresh / 2, budget + interval / 200);
        const Time step = std::min({Time{500}, interval / 100, budget});
        const Time shift = std::abs(error) < 50 ? 0 : std::clamp(error / 8, -step, step);
        budget -= std::abs(shift);
        return shift;
    }
};
}  // namespace display_pacing
