#pragma once

#include <adptsysc/adpt-optimizer-base.hh>

#include <sstream>

namespace adptsysc {

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class APAOptimizer : public AdaptiveOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = AdaptiveOptimizer<SampleT, CoeffT, WorkT>;
  using RealT = typename Base::RealT;
  using RealVec = typename Base::RealVec;
  using WorkVec = typename Base::WorkVec;
  using WorkMat = typename Base::WorkMat;
  using CoeffVec = typename Base::CoeffVec;
  using SelectorMat = Eigen::Matrix<RealT, Eigen::Dynamic, Eigen::Dynamic>;
  using Base::allocate;

  enum class SelectorMode {
    TopEnergy,
    Random,
    External,
  };

  explicit APAOptimizer(const json &params = json::object()) : APAOptimizer(params, Method::APA, "apa") {}

  void allocate(std::size_t count) override {
    const bool valid_partial_count = (method != Method::Partial) || (max_update <= count);
    require_arg(valid_partial_count, "max_update cannot exceed n_weights");

    if (selector_mode == SelectorMode::External && up_selector.size() != 0) {
      require_arg(up_selector.rows() == Eigen::Index(count), "external selector row count mismatch");
    }
    Base::allocate(count);
  }

  void reset() override {
    Base::reset();
    X_hist = WorkMat::Zero(this->n_weights, P + 1);
    d_hist = WorkVec::Zero(P + 1);
    last_selected_mask = RealVec::Zero(this->n_weights);
    last_mu_sm = RealT(0);
    total_selected = 0;
    sum_mu_sm = RealT(0);
    min_mu_sm = std::numeric_limits<RealT>::infinity();
    max_mu_sm_seen = RealT(0);
    rng.seed(seed);
  }

  void step_update(const AFStepState<SampleT> &state, Eigen::Ref<WorkVec> weights,
                   Eigen::Ref<CoeffVec> *coeffs = nullptr) override {
    const WorkVec x = this->check_step(state, weights, coeffs);

    // Evaluate a possibly invalid external selector before changing projection history.
    if (method == Method::Partial && selector_mode == SelectorMode::External) {
      last_selected_mask = external_mask();
    }

    if (P > 0) {
      X_hist.rightCols(P) = X_hist.leftCols(P).eval();
      d_hist.tail(P) = d_hist.head(P).eval();
    }
    X_hist.col(0) = x;
    d_hist[0] = WorkT(state.d);
    this->last_error = d_hist[0] - weights.dot(x);
    last_mu_sm = RealT(0);

    WorkMat selected = X_hist;
    if (method == Method::Partial) {
      if (selector_mode != SelectorMode::External) {
        last_selected_mask = select_mask();
      }
      const auto active_rows = (last_selected_mask.array() > 0).count();
      total_selected += static_cast<std::size_t>(active_rows);
      selected = last_selected_mask.asDiagonal() * X_hist;
    } else {
      last_selected_mask.setOnes();
    }

    const bool violation = (method == Method::APA) || (std::abs(this->last_error) > gamma_bar);
    const bool can_update = violation && (this->mu > 0) && (selected.squaredNorm() > 0);
    bool updated = false;

    if (can_update) {
      WorkMat gram = X_hist.adjoint() * selected;
      gram.diagonal().array() += WorkT(delta);

      WorkVec rhs = WorkVec::Zero(P + 1);
      if (method == Method::APA) {
        const WorkVec error = d_hist - (weights.adjoint() * X_hist).transpose();
        rhs = this->mu * error.conjugate();
      } else {
        const RealT error_mag = std::max(std::abs(this->last_error), this->eps);
        last_mu_sm = this->mu * (RealT(1) - gamma_bar / error_mag);
        rhs[0] = last_mu_sm * Eigen::numext::conj(this->last_error);
      }

      const WorkVec correction = adaptive_detail::solve_projection<WorkMat, WorkVec>(gram, rhs);
      weights.noalias() += selected * correction;
      updated = true;

      sum_mu_sm += last_mu_sm;
      min_mu_sm = std::min(min_mu_sm, last_mu_sm);
      max_mu_sm_seen = std::max(max_mu_sm_seen, last_mu_sm);
    }

    this->finish_step(weights, coeffs, updated);
  }

  void update_hyperparams(const json &params) override {
    const auto common = this->read_step_params(params);
    RealT next_delta = adaptive_detail::real_param(params, "delta", delta);
    next_delta = adaptive_detail::real_param(params, "gamma", next_delta);
    const RealT next_bound = adaptive_detail::real_param(params, "gamma_bar", gamma_bar);
    auto next_order = adaptive_detail::size_param(params, "P", P);
    next_order = adaptive_detail::size_param(params, "projection_order", next_order);
    const auto next_update = adaptive_detail::size_param(params, "max_update", max_update);
    const auto next_seed = adaptive_detail::size_param(params, "seed", seed);
    const auto next_selector = parse_selector(params.value("selector_mode", selector_name()));

    const bool valid_bounds = (next_delta >= 0) && (next_bound >= 0);
    const bool valid_max_update =
        (method != Method::Partial) || (this->n_weights == 0) || (next_update <= this->n_weights);
    const bool valid_seed = (next_seed <= std::numeric_limits<std::uint32_t>::max());

    require_arg(valid_bounds, "regularization and membership bound must be nonnegative");
    require_arg(next_update > 0, "max_update must be positive");
    require_arg(valid_max_update, "max_update cannot exceed n_weights");
    require_arg(valid_seed, "seed exceeds uint32 range");

    if (next_selector == SelectorMode::External && up_selector.size() != 0 && this->n_weights != 0) {
      require_arg(up_selector.rows() == Eigen::Index(this->n_weights), "external selector row count mismatch");
    }

    const bool restart = (next_order != P);
    this->apply_step_params(common);
    delta = next_delta;
    gamma_bar = next_bound;
    P = next_order;
    max_update = next_update;
    selector_mode = next_selector;

    if (seed != next_seed) {
      seed = static_cast<std::uint32_t>(next_seed);
      rng.seed(seed);
    }
    if (restart && this->n_weights != 0) {
      reset();
    }
  }

  json get_hyperparams() const override {
    json result = {
        {"otype", type_name},
        {"mu", this->mu},
        {"eps", this->eps},
        {"gamma", delta},
        {"delta", delta},
        {"P", P},
        {"n_weights", this->n_weights},
    };
    if (method != Method::APA) {
      result["gamma_bar"] = gamma_bar;
    }
    if (method == Method::Partial) {
      result.update({
          {"max_update", max_update},
          {"selector_mode", selector_name()},
          {"seed", seed},
      });
    }
    return result;
  }

  RealT get_last_mu_sm() const {
    return last_mu_sm;
  }

  const RealVec &get_last_selected_mask() const {
    return last_selected_mask;
  }

  RealT get_average_selected_count() const {
    if (this->n_iters == 0) {
      return RealT(0);
    }
    return RealT(total_selected) / RealT(this->n_iters);
  }

  template <typename Derived>
  void set_up_selector(const Eigen::MatrixBase<Derived> &selector) {
    SelectorMat next = selector.template cast<RealT>();
    const bool entries_in_range = next.allFinite() && (next.array() >= 0).all() && (next.array() <= 1).all();
    const bool matching_rows = (this->n_weights == 0) || (next.rows() == Eigen::Index(this->n_weights));

    require_arg(entries_in_range, "selector entries must be finite weights in [0,1]");
    require_arg(matching_rows, "external selector must have n_weights rows");
    up_selector = std::move(next);
  }

  void clear_up_selector() {
    up_selector.resize(0, 0);
  }

  json analyze_updates() const {
    return {
        {"gamma_bar", gamma_bar},
        {"projection_order", P},
        {"projection_dimension", P + 1},
        {"max_update", max_update},
        {"selector_mode", selector_name()},
        {"delta", delta},
        {"n_updates", this->n_updates},
        {"update_rate", this->get_update_rate()},
        {"average_selected_count", get_average_selected_count()},
        {"mean_mu_sm", this->n_updates ? sum_mu_sm / RealT(this->n_updates) : RealT(0)},
        {"min_mu_sm", this->n_updates ? min_mu_sm : RealT(0)},
        {"max_mu_sm", max_mu_sm_seen},
    };
  }

protected:
  enum class Method {
    APA,
    Membership,
    Partial,
  };

  APAOptimizer(const json &params, Method method, std::string name) : method(method), type_name(std::move(name)) {
    this->mu = (method == Method::APA) ? RealT(0.1) : RealT(1);
    if (method == Method::Partial) {
      P = 3;
      delta = RealT(1e-3);
    }
    update_hyperparams(params);
  }

  json save_state() const override {
    std::ostringstream generator;
    generator << rng;
    return {
        {"X_hist", adaptive_detail::matrix_json(X_hist)},
        {"d_hist", adaptive_detail::matrix_json(d_hist)},
        {"selector", adaptive_detail::matrix_json(up_selector)},
        {"rng", generator.str()},
        {"last_mask", adaptive_detail::matrix_json(last_selected_mask)},
        {"last_mu", last_mu_sm},
        {"total_selected", total_selected},
        {"sum_mu", sum_mu_sm},
        {"min_mu", this->n_updates ? json(min_mu_sm) : json(nullptr)},
        {"max_mu", max_mu_sm_seen},
    };
  }

  void restore_state(const json &saved) override {
    X_hist = adaptive_detail::matrix_value<WorkMat>(saved.at("X_hist"), this->n_weights, P + 1);
    d_hist = adaptive_detail::matrix_value<WorkVec>(saved.at("d_hist"), P + 1, 1);

    const auto &selector = saved.at("selector");
    const auto rows = adaptive_detail::size_param(selector, "rows", 0);
    const auto cols = adaptive_detail::size_param(selector, "cols", 0);
    require_arg(rows == 0 || rows == this->n_weights, "checkpoint selector row mismatch");

    up_selector = adaptive_detail::matrix_value<SelectorMat>(selector, rows, cols);
    const bool valid_selector_entries = (up_selector.array() >= 0).all() && (up_selector.array() <= 1).all();
    require_arg(valid_selector_entries, "checkpoint selector entries must lie in [0,1]");

    last_selected_mask = adaptive_detail::matrix_value<RealVec>(saved.at("last_mask"), this->n_weights, 1);
    last_mu_sm = adaptive_detail::real_param(saved, "last_mu", RealT(0));
    total_selected = adaptive_detail::size_param(saved, "total_selected", 0);
    sum_mu_sm = adaptive_detail::real_param(saved, "sum_mu", RealT(0));
    min_mu_sm = saved.at("min_mu").is_null() ? std::numeric_limits<RealT>::infinity()
                                             : adaptive_detail::real_param(saved, "min_mu", RealT(0));
    max_mu_sm_seen = adaptive_detail::real_param(saved, "max_mu", RealT(0));

    std::istringstream generator(saved.at("rng").get<std::string>());
    require_arg(static_cast<bool>(generator >> rng), "invalid random generator checkpoint");
  }

private:
  SelectorMode parse_selector(const std::string &value) const {
    if (eq_nocase(value, "topEnergy") || eq_nocase(value, "top_energy")) {
      return SelectorMode::TopEnergy;
    }
    if (eq_nocase(value, "random")) {
      return SelectorMode::Random;
    }
    if (eq_nocase(value, "external")) {
      return SelectorMode::External;
    }
    throw std::invalid_argument("selector_mode must be topEnergy, random or external");
  }

  std::string selector_name() const {
    if (selector_mode == SelectorMode::Random) {
      return "random";
    }
    if (selector_mode == SelectorMode::External) {
      return "external";
    }
    return "topEnergy";
  }

  RealVec external_mask() const {
    require_arg(up_selector.rows() == Eigen::Index(this->n_weights), "external selector is missing");
    if (this->n_iters >= static_cast<std::size_t>(up_selector.cols())) {
      throw std::out_of_range("external selector has fewer columns than input iterations");
    }
    return up_selector.col(this->n_iters);
  }

  RealVec select_mask() {
    RealVec mask = RealVec::Zero(this->n_weights);
    if (selector_mode == SelectorMode::Random) {
      // Preserve the uploaded Python/C++ Bernoulli selector semantics; max_update applies to TopEnergy.
      std::bernoulli_distribution choose(0.5);
      for (Eigen::Index i = 0; i < mask.size(); ++i) {
        mask[i] = choose(rng) ? RealT(1) : RealT(0);
      }
      return mask;
    }

    std::vector<std::size_t> rows(this->n_weights);
    std::iota(rows.begin(), rows.end(), 0);
    std::partial_sort(rows.begin(), rows.begin() + max_update, rows.end(), [&](auto a, auto b) {
      const RealT energy_a = X_hist.row(a).squaredNorm();
      const RealT energy_b = X_hist.row(b).squaredNorm();
      if (energy_a != energy_b) {
        return energy_a > energy_b;
      }
      return a < b;
    });

    for (std::size_t i = 0; i < max_update; ++i) {
      mask[rows[i]] = RealT(1);
    }
    return mask;
  }

  Method method;
  std::string type_name;
  std::size_t P = 1;
  RealT delta = RealT(1e-6);
  RealT gamma_bar = RealT(0);
  std::size_t max_update = 5;
  SelectorMode selector_mode = SelectorMode::TopEnergy;
  std::uint32_t seed = 0;
  std::mt19937 rng{seed};
  WorkMat X_hist;
  WorkVec d_hist;
  SelectorMat up_selector;
  RealVec last_selected_mask;
  RealT last_mu_sm = RealT(0);
  RealT sum_mu_sm = RealT(0);
  RealT min_mu_sm = std::numeric_limits<RealT>::infinity();
  RealT max_mu_sm_seen = RealT(0);
  std::size_t total_selected = 0;
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class SMAPAOptimizer : public APAOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = APAOptimizer<SampleT, CoeffT, WorkT>;

  explicit SMAPAOptimizer(const json &params = json::object()) : Base(params, Base::Method::Membership, "sm_apa") {}
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class SMPUAPOptimizer : public APAOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = APAOptimizer<SampleT, CoeffT, WorkT>;

  explicit SMPUAPOptimizer(const json &params = json::object()) : Base(params, Base::Method::Partial, "sm_puap") {}
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class SMNLMSOptimizer : public SMAPAOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = SMAPAOptimizer<SampleT, CoeffT, WorkT>;

  explicit SMNLMSOptimizer(const json &params = json::object()) : Base(configuration(params)) {}

  void update_hyperparams(const json &params) override {
    Base::update_hyperparams(configuration(params));
  }

  json get_hyperparams() const override {
    json result = Base::get_hyperparams();
    result["otype"] = "sm_nlms";
    return result;
  }

private:
  static json configuration(json params) {
    const std::size_t order_p = adaptive_detail::size_param(params, "P", 0);
    const std::size_t order_proj = adaptive_detail::size_param(params, "projection_order", 0);
    require_arg((order_p == 0) && (order_proj == 0), "SM-NLMS has projection order zero");
    params["P"] = 0;
    return params;
  }
};

template <typename SampleT, typename CoeffT = SampleT, typename WorkT = SampleT>
class SMBNLMSOptimizer : public AdaptiveOptimizer<SampleT, CoeffT, WorkT> {
public:
  using Base = AdaptiveOptimizer<SampleT, CoeffT, WorkT>;
  using RealT = typename Base::RealT;
  using WorkVec = typename Base::WorkVec;
  using CoeffVec = typename Base::CoeffVec;
  using Base::allocate;

  explicit SMBNLMSOptimizer(const json &params = json::object()) {
    this->mu = RealT(1);
    update_hyperparams(params);
  }

  void reset() override {
    Base::reset();
    previous_input = WorkVec::Zero(this->n_weights);
    previous_desired = WorkT(0);
    n_corrections = 0;
    n_singular = 0;
  }

  void step_update(const AFStepState<SampleT> &state, Eigen::Ref<WorkVec> weights,
                   Eigen::Ref<CoeffVec> *coeffs = nullptr) override {
    const WorkVec x = this->check_step(state, weights, coeffs);
    const WorkT error = WorkT(state.d) - weights.dot(x);
    this->last_error = error;

    const RealT energy = x.squaredNorm();
    const bool should_update = (std::abs(error) > gamma_bar) && (energy > this->eps) && (this->mu > 0);
    bool updated = false;

    if (should_update) {
      const RealT step = this->mu * (RealT(1) - gamma_bar / std::abs(error));
      WorkVec direction = x / (energy + delta);

      if (algorithm == 2 && this->n_iters > 0) {
        const RealT previous_energy = previous_input.squaredNorm();
        const WorkT cross = x.dot(previous_input);
        const RealT determinant = energy * previous_energy - std::norm(cross);
        if (previous_energy > this->eps && determinant > this->eps) {
          direction = (previous_energy * x - Eigen::numext::conj(cross) * previous_input) / (determinant + delta);
        } else {
          ++n_singular;
        }
      }

      weights.noalias() += step * Eigen::numext::conj(error) * direction;
      updated = true;

      if (algorithm == 1 && this->n_iters > 0) {
        const WorkT previous_error = previous_desired - weights.dot(previous_input);
        if (std::abs(previous_error) > gamma_bar) {
          const WorkVec perpendicular = previous_input - x.dot(previous_input) * x / energy;
          const RealT perpendicular_energy = perpendicular.squaredNorm();
          if (perpendicular_energy > this->eps) {
            const RealT correction = this->mu * (RealT(1) - gamma_bar / std::abs(previous_error));
            weights.noalias() +=
                correction * Eigen::numext::conj(previous_error) * perpendicular / (perpendicular_energy + delta);
            ++n_corrections;
          } else {
            ++n_singular;
          }
        }
      }
    }

    previous_input = x;
    previous_desired = WorkT(state.d);
    this->finish_step(weights, coeffs, updated);
  }

  void update_hyperparams(const json &params) override {
    const auto common = this->read_step_params(params);
    const RealT next_bound = adaptive_detail::real_param(params, "gamma_bar", gamma_bar);
    const RealT next_delta = adaptive_detail::real_param(params, "delta", delta);
    const int next_algorithm = params.value("algorithm", algorithm);

    require_arg(next_bound >= 0 && next_delta >= 0, "gamma_bar and delta must be nonnegative");
    require_arg(next_algorithm == 1 || next_algorithm == 2, "SM-BNLMS algorithm must be 1 or 2");

    this->apply_step_params(common);
    gamma_bar = next_bound;
    delta = next_delta;
    algorithm = next_algorithm;
  }

  json get_hyperparams() const override {
    return {
        {"otype", "sm_bnlms"},          {"mu", this->mu}, {"eps", this->eps},
        {"gamma_bar", gamma_bar},       {"delta", delta}, {"algorithm", algorithm},
        {"n_weights", this->n_weights},
    };
  }

  json analyze_updates() const {
    return {
        {"n_updates", this->n_updates},
        {"n_corrections", n_corrections},
        {"n_singular", n_singular},
        {"update_rate", this->get_update_rate()},
    };
  }

protected:
  json save_state() const override {
    return {
        {"previous_input", adaptive_detail::matrix_json(previous_input)},
        {"previous_desired", adaptive_detail::scalar_json(previous_desired)},
        {"n_corrections", n_corrections},
        {"n_singular", n_singular},
    };
  }

  void restore_state(const json &saved) override {
    previous_input = adaptive_detail::matrix_value<WorkVec>(saved.at("previous_input"), this->n_weights, 1);
    previous_desired = adaptive_detail::scalar_value<WorkT>(saved.at("previous_desired"));
    n_corrections = adaptive_detail::size_param(saved, "n_corrections", 0);
    n_singular = adaptive_detail::size_param(saved, "n_singular", 0);
  }

private:
  RealT gamma_bar = RealT(0);
  RealT delta = RealT(1e-2);
  int algorithm = 2;
  WorkVec previous_input;
  WorkT previous_desired = WorkT(0);
  std::size_t n_corrections = 0;
  std::size_t n_singular = 0;
};

} // namespace adptsysc
