#include <pqxx/pqxx>

namespace atlas::database {
bool libpqxx_available() noexcept { return true; }
}  // namespace atlas::database
