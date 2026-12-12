#pragma once

#include <cstdint>
#include <string>

// Bloodborne 1.09 address spaces. Ghidra uses the
// 0x800000000 image base; bbhost maps the ELF at GuestMemory::slide
// (preferred 0x400000). ELF file VA = Ghidra VA - kGhidraBase.

constexpr std::uint64_t kGhidraBase = 0x800000000ull;
constexpr std::uint64_t kPreferredGuestSlide = 0x400000ull;

// SHA-256 of eboot-109-decrypted.bin, the reference 1.09 build.
constexpr const char kEboot109Sha256[] =
    "941f887a562aae054fac35af8cc8f27cf075f3d4cc2e029fb5ae2a663aaa5ae7";

// The other 1.09 regional builds. Their code layout is the reference
// build's (Lantern Engine and bloodborne-pc-vulkan patch all of these
// titles with one address set), so the same tables apply; the dump's
// TITLE_ID, read from param.sfo, says which one is loaded.
constexpr const char* const kKnown109Titles[] = {"CUSA00207", "CUSA00208", "CUSA00299",
                                                 "CUSA00900", "CUSA01363", "CUSA03014",
                                                 "CUSA03023", "CUSA03173", "CUSA03179"};

// A known 1.09 build: the reference eboot itself (its SHA-256 over the ELF,
// unpacked when the file is a SELF), or a known title's dump at APP_VER
// 01.09. ElfImage::known_109 carries the answer into the engine.
inline bool eboot_known_109(const std::string& sha256, const std::string& title_id,
                            const std::string& app_ver) {
    if (sha256 == kEboot109Sha256) {
        return true;
    }
    if (app_ver != "01.09") {
        return false;
    }
    for (const char* id : kKnown109Titles) {
        if (title_id == id) {
            return true;
        }
    }
    return false;
}

inline constexpr std::uint64_t elf_from_ghidra(std::uint64_t ghidra_va) {
    return ghidra_va - kGhidraBase;
}

inline constexpr std::uint64_t guest_from_elf(std::uint64_t elf_va, std::uint64_t slide) {
    return slide + elf_va;
}

inline constexpr std::uint64_t guest_from_ghidra(std::uint64_t ghidra_va, std::uint64_t slide) {
    return guest_from_elf(elf_from_ghidra(ghidra_va), slide);
}
