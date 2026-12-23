#include "clk/cpu_kernels.h"

#include <stdint.h>
#include <string.h>

uint16_t clk_float_to_half(float x) {
  uint32_t bits;
  memcpy(&bits, &x, sizeof(bits));
  uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = (int32_t)((bits >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = bits & 0x7fffffu;

  if (((bits >> 23) & 0xffu) == 0xffu) {
    /* Inf / NaN */
    uint16_t out = (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0u));
    return out;
  }
  if (exp <= 0) {
    if (exp < -10) {
      return (uint16_t)sign;
    }
    mant |= 0x800000u;
    uint32_t shift = (uint32_t)(14 - exp);
    uint32_t half_mant = mant >> shift;
    uint32_t round_bit = (mant >> (shift - 1)) & 1u;
    uint32_t sticky = mant & ((1u << (shift - 1)) - 1u);
    if (round_bit && (sticky || (half_mant & 1u))) {
      half_mant += 1u;
    }
    return (uint16_t)(sign | half_mant);
  }
  if (exp >= 31) {
    return (uint16_t)(sign | 0x7c00u);
  }
  uint16_t half_mant = (uint16_t)(mant >> 13);
  uint32_t round_bit = (mant >> 12) & 1u;
  uint32_t sticky = mant & 0xfffu;
  uint16_t out = (uint16_t)(sign | ((uint32_t)exp << 10) | half_mant);
  if (round_bit && (sticky || (half_mant & 1u))) {
    out += 1u;
  }
  return out;
}

float clk_half_to_float(uint16_t h) {
  uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
  uint32_t exp = ((uint32_t)h >> 10) & 0x1fu;
  uint32_t mant = (uint32_t)h & 0x3ffu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 127 - 15 + 1;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        exp -= 1;
      }
      mant &= 0x3ffu;
      bits = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float out;
  memcpy(&out, &bits, sizeof(out));
  return out;
}
