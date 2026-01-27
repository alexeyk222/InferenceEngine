#pragma once

#include <chrono>
#include <string>
#include <vector>
#include <map>
#include <fstream>
#include <iostream>

namespace core {

struct ProfileResult {
    std::string name;
    double duration_ms;
};

class Profiler {
private:
    std::map<std::string, std::vector<double> > measurements_;

public:
    void Record(const std::string& name, double duration_ms) {
        measurements_[name].push_back(duration_ms);
    }

    void ExportCSV(const std::string& filename) {
        std::ofstream out(filename);
        if (!out.is_open()) {
            std::cerr << "Failed to open " << filename << " for export\n";
            return;
        }

        out << "Name,Count,Avg_ms,Min_ms,Max_ms\n";
        for (const auto& entry : measurements_) {
            const auto& name = entry.first;
            const auto& times = entry.second;
            if (times.empty()) {
                continue;
            }
            
            double sum = 0;
            double min_t = times[0];
            double max_t = times[0];
            for (double t : times) {
                sum += t;
                if (t < min_t) min_t = t;
                if (t > max_t) max_t = t;
            }
            double avg = sum / times.size();

            out << name << "," << times.size() << "," << avg << "," << min_t << "," << max_t << "\n";
        }
        std::cout << "Exported profile results to " << filename << "\n";
    }

    void ExportCSVWithParams(const std::string& filename,
                             const std::string& scenario,
                             const std::string& params,
                             bool append = false) {
        std::ofstream out;
        if (append) {
            out.open(filename, std::ios::app);
        } else {
            out.open(filename);
        }
        if (!out.is_open()) {
            std::cerr << "Failed to open " << filename << " for export\n";
            return;
        }

        if (!append) {
            out << "Scenario,Params,Name,Count,Avg_ms,Min_ms,Max_ms\n";
        }
        for (const auto& entry : measurements_) {
            const auto& name = entry.first;
            const auto& times = entry.second;
            if (times.empty()) {
                continue;
            }

            double sum = 0;
            double min_t = times[0];
            double max_t = times[0];
            for (double t : times) {
                sum += t;
                if (t < min_t) min_t = t;
                if (t > max_t) max_t = t;
            }
            double avg = sum / times.size();

            out << scenario << "," << params << "," << name << "," << times.size() << "," << avg << "," << min_t << "," << max_t << "\n";
        }
        std::cout << "Exported profile results to " << filename << "\n";
    }

    void ExportTimingsCSV(const std::string& filename) {
        std::ofstream out(filename);
        if (!out.is_open()) {
            std::cerr << "Failed to open " << filename << " for export\n";
            return;
        }

        out << "Name,Duration_ms\n";
        for (const auto& entry : measurements_) {
            const auto& name = entry.first;
            const auto& times = entry.second;
            for (double t : times) {
                out << name << "," << t << "\n";
            }
        }
        std::cout << "Exported profile timings to " << filename << "\n";
    }
};

class Timer {
private:
    std::chrono::high_resolution_clock::time_point start_;
    std::string name_;
    Profiler& profiler_;

public:
    Timer(const std::string& name, Profiler& profiler) 
        : name_(name), profiler_(profiler) {
        start_ = std::chrono::high_resolution_clock::now();
    }

    ~Timer() {
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> elapsed = end - start_;
        profiler_.Record(name_, elapsed.count());
    }
};

} // namespace core
