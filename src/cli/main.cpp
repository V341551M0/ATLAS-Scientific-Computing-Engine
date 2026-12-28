#include "atlas/core/version.hpp"

#include <iostream>

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    std::cout << atlas::core::kProjectName << " " << atlas::core::version_string()
              << " — " << atlas::core::kProjectTagline << '\n';
    return 0;
}
