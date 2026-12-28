#include "atlas/core/error.hpp"

namespace atlas::core {

std::string_view error_code_name(ErrorCode code) noexcept {
    switch (code) {
        case ErrorCode::invalid_argument: return "invalid_argument";
        case ErrorCode::domain_error: return "domain_error";
        case ErrorCode::out_of_range: return "out_of_range";
        case ErrorCode::singular_matrix: return "singular_matrix";
        case ErrorCode::not_converged: return "not_converged";
        case ErrorCode::parse_error: return "parse_error";
        case ErrorCode::io_error: return "io_error";
        case ErrorCode::database_error: return "database_error";
        case ErrorCode::configuration_error: return "configuration_error";
        case ErrorCode::not_implemented: return "not_implemented";
        case ErrorCode::numerical_error: return "numerical_error";
        case ErrorCode::internal_error: return "internal_error";
    }
    return "unknown";
}

std::string AtlasError::build_what(ErrorCode code, const std::string& message,
                                   const std::string& context) {
    std::string result = "[";
    result += error_code_name(code);
    result += "] ";
    if (!context.empty()) {
        result += context;
        result += ": ";
    }
    result += message;
    return result;
}

}  // namespace atlas::core
