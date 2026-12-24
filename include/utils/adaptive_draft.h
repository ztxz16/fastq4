#pragma once
#include <fastllm_runtime/draft_stats.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace q4core {

// One owner per execution shape (model, draft algorithm and live batch size).
// The caller supplies wall times in milliseconds. No device or sampler state
// is owned here. A window counts proposals, excluding the mandatory target row.
class AdaptiveDraftWindow : private flrt::draft::Statistics {
    static constexpr double fallbackSlope = 0.05;
    struct VerificationCost : flrt::draft::Statistics::VerificationCost {
        int probes = 0;
    };

    // Pooled acceptance calibrates unseen suffix positions and stale
    // continuation cells without overriding higher conditional acceptance
    // learned at deep positions reached on long runs.
    ConfidenceBins pooled;
    std::array<ContinuationEstimate, numBins> continuation;
    std::vector<VerificationCost> verify;
    std::vector<Position> positions;
    Cost firstDraft, nextDraft;
    double costBaseline = 0;
    double costSlope = 0;
    int prevWidth = 0;
    double prevElapsed = 0;
    int round = 0;
    double lastTime = 0, expected = 0, spent = 0;
    std::vector<double> survival;

    double EffectiveResidual(int width) const {
        return residual(verify[width], round);
    }

    double VerifyCost(int width) const {
        if (!(costBaseline > 0)) return 1 + fallbackSlope * (width - 1);
        return std::max(1e-3, costBaseline + costSlope * (width - 1) + EffectiveResidual(width));
    }

    void UpdateSlope(int width, double elapsed) {
        if (prevWidth <= 0 || width == prevWidth) return;
        const double slope = std::clamp((elapsed - prevElapsed) / (width - prevWidth),
                                        0.0, 0.25 * costBaseline);
        costSlope += 0.05 * (slope - costSlope);
    }

    template<class Peak>
    bool Extend(int index, Peak peak, double &added, double &next) {
        added = 0;
        next = 0;
        for (int lane = 0; lane < int(survival.size()); ++lane) {
            const double p = peak(lane);
            if (!(p >= 0 && p <= 1)) return false;
            const int bin = Position::Bin(p);
            const double base = pooled[bin].Predict(p);
            survival[lane] *= positions[index].bins[bin].Predict(base);
            added += survival[lane];
            next += survival[lane] * continuation[bin].PredictAt(base, round);
        }
        return true;
    }

    bool ShouldContinue(int index, int limit, double tokens, double next, double added,
                        double bestStop, double baseSpent, double stepCost) const {
        if (index + 1 >= limit || added <= 0) return false;
        const double survivalRate = next / added;
        double projected = tokens;
        for (int w = index + 2; w <= limit; ++w) {
            projected += next;
            const double elapsed = VerifyCost(w) + baseSpent + (w - index - 1) * stepCost;
            if (projected > bestStop * elapsed) return true;
            next *= survivalRate;
        }
        return false;
    }

public:
    enum class Action { Discard, Finish, Continue };

    int Limit() const { return int(positions.size()); }
    void Reset(int limit) {
        limit = std::max(0, limit);
        if (limit == Limit()) return;
        *this = AdaptiveDraftWindow();
        positions.resize(limit);
        verify.resize(limit + 1);
    }

    void ObserveTime(int width, double elapsed) {
        if (width < 1 || width > Limit() || !(elapsed > 0) || !std::isfinite(elapsed)) return;
        ++round;
        auto &entry = verify[width];
        if (!entry.Known()) {
            entry.Record(elapsed, entry.fastest);
            if (!entry.Known()) return;
            if (!(costBaseline > 0)) {
                costBaseline = std::max(1e-3, entry.fastest / (1 + fallbackSlope * (width - 1)));
                costSlope = fallbackSlope * costBaseline;
            } else if (std::abs(entry.fastest - VerifyCost(width)) < 0.25 * costBaseline) {
                UpdateSlope(width, entry.fastest);
            }
            entry.last = round;
            const double fit = costBaseline + costSlope * (width - 1);
            entry.residual = entry.fastest - fit;
            // Sequential MTP may still be capturing dense segments on all
            // three visits. Don't price a rare width permanently at its
            // capture cost. Subsequent warm samples learn actual cliffs.
            if (firstDraft.samples)
                entry.residual = std::min(entry.residual, fallbackSlope * fit);
            prevWidth = width;
            prevElapsed = entry.fastest;
            return;
        }
        const double predicted = VerifyCost(width);
        // Reject secondary graph captures (e.g. short->indexed QSA transition)
        // and transient stalls; adapt if a large latency shift persists.
        if (entry.Transient(elapsed > 1.5 * predicted)) {
            prevWidth = 0;
            return;
        }
        const double bounded = std::clamp(elapsed, 0.5 * predicted, 1.5 * predicted);
        UpdateSlope(width, bounded);
        entry.residual = EffectiveResidual(width);
        entry.last = round;
        const double error = bounded - VerifyCost(width);
        costBaseline = std::max(1e-3, costBaseline + 0.15 * error);
        entry.residual += 0.10 * error;
        prevWidth = width;
        prevElapsed = bounded;
    }

    void ObservePrefix(const std::vector<float> &peaks, int width, int accepted) {
        const int count = std::min({Limit(), width, accepted + 1, int(peaks.size())});
        for (int i = 0; i < count; ++i) {
            const double p = peaks[i];
            if (!(p >= 0 && p <= 1)) continue;
            const int bin = Position::Bin(p);
            const bool hit = i < accepted;
            pooled[bin].Update(hit);
            positions[i].bins[bin].Update(hit);
            if (i + 1 < count) continuation[bin].UpdateAt(i + 1 < accepted, round);
        }
    }

    // Strictly causal prefix selection for block proposals (e.g. DFlash2 whose
    // candidate selector conditions q_i on the previous draw X_{i-1}). Deciding
    // whether to keep position i only inspects distributions at <= i so an
    // earlier draw is never discarded based on a later conditioned distribution.
    // Once W >= i + 1 is committed, inspecting q_{i+1} for {W >= i + 2} is both
    // free (draft already computed) and strictly causal.
    template<class Peak>
    int BlockWidth(int batch, int limit, Peak peak) {
        limit = std::min(limit, Limit());
        if (batch <= 0 || limit <= 0) return 0;
        if (limit == 1) return 1;
        survival.assign(batch, 1);
        double tokens = batch;
        for (int i = 0; i < limit; ++i) {
            double added = 0, next = 0;
            if (!Extend(i, [&](int lane) { return peak(lane, i); }, added, next))
                return limit;
            const double keep = (tokens + added) / VerifyCost(i + 1);
            const double drop = i ? tokens / VerifyCost(i) : 0;
            tokens += added;
            if (i == 0 || keep > drop) continue;
            if (!ShouldContinue(i, limit, tokens, next, added, drop, 0, 0))
                return i;
        }
        return limit;
    }

    void BeginSequence(int batch, double now) {
        survival.assign(std::max(0, batch), 1);
        expected = survival.size();
        lastTime = now;
        spent = 0;
    }

    // Only q at this position and earlier is visible. Never undo an earlier
    // decision after seeing a later distribution conditioned on that draw.
    Action Step(int index, const float *peaks, double now) {
        if (index < 0 || index >= Limit() || survival.empty()) return Action::Discard;
        if (!peaks) return Action::Finish;
        auto &cost = index ? nextDraft : firstDraft;
        cost.Update(now - lastTime);
        lastTime = now;
        spent += cost.value;
        double added = 0, next = 0;
        if (!Extend(index, [&](int lane) { return peaks[lane]; }, added, next))
            return Action::Finish;
        const double current = VerifyCost(index + 1) + spent;
        // This proposal has already been computed. Only extra verification
        // time is still avoidable. Always keep a valid one-proposal prefix.
        const double keep = (expected + added) / current;
        const double drop = index ? expected / (VerifyCost(index) + spent) : 0;
        const Action stop = index && drop >= keep ? Action::Discard : Action::Finish;
        expected += added;
        // The first continuation may capture a graph. Pricing every future
        // step at that one cold sample can prevent a second observation forever.
        // Use the first step as a ceiling only until continuations warm up.
        const double step = nextDraft.Known() ? nextDraft.value :
            (nextDraft.value > 0 ? std::min(firstDraft.value, nextDraft.value) : firstDraft.value);
        if (ShouldContinue(index, Limit(), expected, next, added, std::max(keep, drop), spent, step))
            return Action::Continue;
        // Probe a cold continuation only when the current prefix is likely
        // to survive and the next proposal would pay at the fitted cost.
        // No future or sampled token is inspected. Never skip a proposal.
        const int width = index + 2;
        if (width <= Limit() && costBaseline > 0 && !verify[width].Known() &&
            verify[width].probes < warmupSamples &&
            added >= 0.75 * survival.size() &&
            (expected + added) > std::max(keep, drop) * (VerifyCost(width) + spent + step)) {
            // A later peak may discard this proposal or extend past this
            // width. Bound exploration even if we never verify it directly.
            ++verify[width].probes;
            return Action::Continue;
        }
        return stop;
    }
};

} // namespace q4core
