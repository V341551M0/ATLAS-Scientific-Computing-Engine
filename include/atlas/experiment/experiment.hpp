#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace atlas::experiment {

enum class ExperimentStatus { created, running, completed, failed };

std::string_view experiment_status_name(ExperimentStatus status) noexcept;

struct Project {
    std::size_t id{0};
    std::string name;
    std::string description;
};

struct ExperimentConfiguration {
    std::string name;
    std::string description;
    std::string algorithm;
    std::map<std::string, std::string> parameters;
};

struct ExperimentResult {
    std::map<std::string, double> metrics;
    std::vector<double> values;
    std::string notes;
};

struct Experiment {
    std::size_t id{0};
    std::size_t project_id{0};
    std::string name;
    std::string description;
    std::string algorithm;
    std::map<std::string, std::string> parameters;
    ExperimentStatus status{ExperimentStatus::created};
    ExperimentResult result;
    std::string error_message;
};

class ExperimentManager {
public:
    std::size_t create_project(const std::string& name, const std::string& description = {});
    std::size_t create_experiment(std::size_t project_id,
                                  const ExperimentConfiguration& configuration);

    void start_experiment(std::size_t experiment_id);
    void complete_experiment(std::size_t experiment_id, ExperimentResult result);
    void fail_experiment(std::size_t experiment_id, const std::string& error_message);

    const Project& project(std::size_t project_id) const;
    const Experiment& experiment(std::size_t experiment_id) const;
    const std::vector<Project>& projects() const noexcept { return projects_; }
    const std::vector<Experiment>& experiments() const noexcept { return experiments_; }
    std::vector<Experiment> experiments_for_project(std::size_t project_id) const;

    std::size_t project_count() const noexcept { return projects_.size(); }
    std::size_t experiment_count() const noexcept { return experiments_.size(); }
    void clear() noexcept;

private:
    Experiment& mutable_experiment(std::size_t experiment_id);
    std::size_t next_project_id_{1};
    std::size_t next_experiment_id_{1};
    std::vector<Project> projects_;
    std::vector<Experiment> experiments_;
};

}  // namespace atlas::experiment
