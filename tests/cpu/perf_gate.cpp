#include "core/host/perf.h"
#include "test_support.h"

#include <string>

namespace {

using seppia::perf::Gate;

// Регрессия на реальный лог: qwen4.cpp:195 сообщает путь из профиля
// (hit(false, ..., is_warn=false)), а настоящий факт приходит позже из
// blas.cpp:361 (hit(true)). До фикса off залипал и лог навсегда печатал
// prefill_gemm_pin=OFF(heuristic cuBLASLt), даже когда pinned работал.
void test_soft_off_is_cleared_by_later_hit_true() {
    Gate g;
    g.hit(false, "heuristic cuBLASLt", false);
    SEPPIA_TEST_CHECK(g.seen);
    SEPPIA_TEST_CHECK(g.off);

    g.hit(true);
    SEPPIA_TEST_CHECK(!g.off);
}

// Настоящий warn-отказ липкий: успешный вызов не должен его маскировать,
// иначе сломанный путь выглядел бы исправным.
void test_warn_off_is_sticky() {
    Gate g;
    g.hit(false, "algo_check_rejected", true);
    SEPPIA_TEST_CHECK(g.off);

    g.hit(true);
    SEPPIA_TEST_CHECK(g.off);
    SEPPIA_TEST_CHECK(g.reason != nullptr);
}

// hit(true) на чистом гейте не должен ничего включать «на всякий случай».
void test_hit_true_on_fresh_gate() {
    Gate g;
    g.hit(true);
    SEPPIA_TEST_CHECK(g.seen);
    SEPPIA_TEST_CHECK(!g.off);
    SEPPIA_TEST_CHECK(g.reason == nullptr);
}

// Повторный мягкий отказ не перезаписывает уже записанную причину.
void test_reason_survives_repeat() {
    Gate g;
    g.hit(false, "disabled by profile", false);
    const std::string first = g.reason != nullptr ? g.reason : "";
    g.hit(false, "другая причина", false);
    const std::string second = g.reason != nullptr ? g.reason : "";
    SEPPIA_TEST_CHECK(first == second);
    SEPPIA_TEST_CHECK(first == "disabled by profile");
}

}  // namespace

int main() {
    return seppia::test::run("perf_gate", [] {
        test_soft_off_is_cleared_by_later_hit_true();
        test_warn_off_is_sticky();
        test_hit_true_on_fresh_gate();
        test_reason_survives_repeat();
    });
}
