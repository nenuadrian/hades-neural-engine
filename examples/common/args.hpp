#pragma once

// A small parser for the "--name value" and "--flag" arguments of the shader examples.

#include <cstdlib>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace examples {

class Args {
public:
    Args(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            std::string key = argv[i];
            if (key.rfind("--", 0) != 0) {
                positional_.push_back(key);
                continue;
            }
            key = key.substr(2);
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
                values_[key] = argv[++i];
            } else {
                values_[key] = "";
            }
        }
    }

    std::string str(const std::string& key, const std::string& fallback) {
        used_.insert(key);
        auto it = values_.find(key);
        return it == values_.end() ? fallback : it->second;
    }
    int integer(const std::string& key, int fallback) {
        used_.insert(key);
        auto it = values_.find(key);
        return it == values_.end() ? fallback : std::stoi(it->second);
    }
    double real(const std::string& key, double fallback) {
        used_.insert(key);
        auto it = values_.find(key);
        return it == values_.end() ? fallback : std::stod(it->second);
    }
    bool flag(const std::string& key) {
        used_.insert(key);
        return values_.count(key) > 0;
    }
    const std::vector<std::string>& positional() const { return positional_; }

    // Call after reading all options, to catch misspelled ones.
    void check_unused() const {
        for (const auto& [key, value] : values_) {
            if (!used_.count(key)) {
                std::cerr << "unknown option --" << key << "\n";
                std::exit(2);
            }
        }
    }

private:
    std::map<std::string, std::string> values_;
    std::set<std::string> used_;
    std::vector<std::string> positional_;
};

}  // namespace examples
