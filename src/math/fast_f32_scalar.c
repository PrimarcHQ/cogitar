#include "cogitar/math/detail/fast_f32_scalar.h"

// Table-assisted scalar fast f32 tables: sin(k*pi/32), 2^(k/64), and 1/(1+i/64), log(1+i/64).
const double cogitar_fast_f32_sin_tab[80] = {
    0x0.0p+0, 0x1.917a6bc29b42cp-4, 0x1.8f8b83c69a60ap-3, 0x1.294062ed59f05p-2,
    0x1.87de2a6aea963p-2, 0x1.e2b5d3806f63bp-2, 0x1.1c73b39ae68c8p-1, 0x1.44cf325091dd6p-1,
    0x1.6a09e667f3bccp-1, 0x1.8bc806b151741p-1, 0x1.a9b66290ea1a3p-1, 0x1.c38b2f180bdb0p-1,
    0x1.d906bcf328d46p-1, 0x1.e9f4156c62ddbp-1, 0x1.f6297cff75cb0p-1, 0x1.fd88da3d12525p-1,
    0x1.0000000000000p+0, 0x1.fd88da3d12525p-1, 0x1.f6297cff75cb0p-1, 0x1.e9f4156c62ddbp-1,
    0x1.d906bcf328d46p-1, 0x1.c38b2f180bdb0p-1, 0x1.a9b66290ea1a3p-1, 0x1.8bc806b151741p-1,
    0x1.6a09e667f3bccp-1, 0x1.44cf325091dd6p-1, 0x1.1c73b39ae68c8p-1, 0x1.e2b5d3806f63bp-2,
    0x1.87de2a6aea963p-2, 0x1.294062ed59f05p-2, 0x1.8f8b83c69a60ap-3, 0x1.917a6bc29b42cp-4,
    0x0.0p+0, -0x1.917a6bc29b42cp-4, -0x1.8f8b83c69a60ap-3, -0x1.294062ed59f05p-2,
    -0x1.87de2a6aea963p-2, -0x1.e2b5d3806f63bp-2, -0x1.1c73b39ae68c8p-1, -0x1.44cf325091dd6p-1,
    -0x1.6a09e667f3bccp-1, -0x1.8bc806b151741p-1, -0x1.a9b66290ea1a3p-1, -0x1.c38b2f180bdb0p-1,
    -0x1.d906bcf328d46p-1, -0x1.e9f4156c62ddbp-1, -0x1.f6297cff75cb0p-1, -0x1.fd88da3d12525p-1,
    -0x1.0000000000000p+0, -0x1.fd88da3d12525p-1, -0x1.f6297cff75cb0p-1, -0x1.e9f4156c62ddbp-1,
    -0x1.d906bcf328d46p-1, -0x1.c38b2f180bdb0p-1, -0x1.a9b66290ea1a3p-1, -0x1.8bc806b151741p-1,
    -0x1.6a09e667f3bccp-1, -0x1.44cf325091dd6p-1, -0x1.1c73b39ae68c8p-1, -0x1.e2b5d3806f63bp-2,
    -0x1.87de2a6aea963p-2, -0x1.294062ed59f05p-2, -0x1.8f8b83c69a60ap-3, -0x1.917a6bc29b42cp-4,
    0x0.0p+0, 0x1.917a6bc29b42cp-4, 0x1.8f8b83c69a60ap-3, 0x1.294062ed59f05p-2,
    0x1.87de2a6aea963p-2, 0x1.e2b5d3806f63bp-2, 0x1.1c73b39ae68c8p-1, 0x1.44cf325091dd6p-1,
    0x1.6a09e667f3bccp-1, 0x1.8bc806b151741p-1, 0x1.a9b66290ea1a3p-1, 0x1.c38b2f180bdb0p-1,
    0x1.d906bcf328d46p-1, 0x1.e9f4156c62ddbp-1, 0x1.f6297cff75cb0p-1, 0x1.fd88da3d12525p-1
};

const float cogitar_fast_f32_exp2_f32[64] = {
    0x1.000000p+0f, 0x1.02c9a4p+0f, 0x1.059b0ep+0f, 0x1.087452p+0f,
    0x1.0b5586p+0f, 0x1.0e3ec4p+0f, 0x1.11301ep+0f, 0x1.1429aap+0f,
    0x1.172b84p+0f, 0x1.1a35bep+0f, 0x1.1d4874p+0f, 0x1.2063b8p+0f,
    0x1.2387a6p+0f, 0x1.26b456p+0f, 0x1.29e9e0p+0f, 0x1.2d285ap+0f,
    0x1.306fe0p+0f, 0x1.33c08cp+0f, 0x1.371a74p+0f, 0x1.3a7db4p+0f,
    0x1.3dea64p+0f, 0x1.4160a2p+0f, 0x1.44e086p+0f, 0x1.486a2cp+0f,
    0x1.4bfdaep+0f, 0x1.4f9b28p+0f, 0x1.5342b6p+0f, 0x1.56f474p+0f,
    0x1.5ab07ep+0f, 0x1.5e76f2p+0f, 0x1.6247ecp+0f, 0x1.662388p+0f,
    0x1.6a09e6p+0f, 0x1.6dfb24p+0f, 0x1.71f75ep+0f, 0x1.75feb6p+0f,
    0x1.7a1148p+0f, 0x1.7e2f34p+0f, 0x1.82589ap+0f, 0x1.868d9ap+0f,
    0x1.8ace54p+0f, 0x1.8f1aeap+0f, 0x1.93737cp+0f, 0x1.97d82ap+0f,
    0x1.9c4918p+0f, 0x1.a0c668p+0f, 0x1.a5503cp+0f, 0x1.a9e6b6p+0f,
    0x1.ae89fap+0f, 0x1.b33a2cp+0f, 0x1.b7f770p+0f, 0x1.bcc1eap+0f,
    0x1.c199bep+0f, 0x1.c67f12p+0f, 0x1.cb720ep+0f, 0x1.d072d4p+0f,
    0x1.d5818ep+0f, 0x1.da9e60p+0f, 0x1.dfc974p+0f, 0x1.e502eep+0f,
    0x1.ea4afap+0f, 0x1.efa1bep+0f, 0x1.f50766p+0f, 0x1.fa7c18p+0f
};

const double cogitar_fast_f32_exp2_f64[64] = {
    0x1.0000000000000p+0, 0x1.02c9a3e778061p+0, 0x1.059b0d3158574p+0, 0x1.0874518759bc8p+0,
    0x1.0b5586cf9890fp+0, 0x1.0e3ec32d3d1a2p+0, 0x1.11301d0125b51p+0, 0x1.1429aaea92de0p+0,
    0x1.172b83c7d517bp+0, 0x1.1a35beb6fcb75p+0, 0x1.1d4873168b9aap+0, 0x1.2063b88628cd6p+0,
    0x1.2387a6e756238p+0, 0x1.26b4565e27cddp+0, 0x1.29e9df51fdee1p+0, 0x1.2d285a6e4030bp+0,
    0x1.306fe0a31b715p+0, 0x1.33c08b26416ffp+0, 0x1.371a7373aa9cbp+0, 0x1.3a7db34e59ff7p+0,
    0x1.3dea64c123422p+0, 0x1.4160a21f72e2ap+0, 0x1.44e086061892dp+0, 0x1.486a2b5c13cd0p+0,
    0x1.4bfdad5362a27p+0, 0x1.4f9b2769d2ca7p+0, 0x1.5342b569d4f82p+0, 0x1.56f4736b527dap+0,
    0x1.5ab07dd485429p+0, 0x1.5e76f15ad2148p+0, 0x1.6247eb03a5585p+0, 0x1.6623882552225p+0,
    0x1.6a09e667f3bcdp+0, 0x1.6dfb23c651a2fp+0, 0x1.71f75e8ec5f74p+0, 0x1.75feb564267c9p+0,
    0x1.7a11473eb0187p+0, 0x1.7e2f336cf4e62p+0, 0x1.82589994cce13p+0, 0x1.868d99b4492edp+0,
    0x1.8ace5422aa0dbp+0, 0x1.8f1ae99157736p+0, 0x1.93737b0cdc5e5p+0, 0x1.97d829fde4e50p+0,
    0x1.9c49182a3f090p+0, 0x1.a0c667b5de565p+0, 0x1.a5503b23e255dp+0, 0x1.a9e6b5579fdbfp+0,
    0x1.ae89f995ad3adp+0, 0x1.b33a2b84f15fbp+0, 0x1.b7f76f2fb5e47p+0, 0x1.bcc1e904bc1d2p+0,
    0x1.c199bdd85529cp+0, 0x1.c67f12e57d14bp+0, 0x1.cb720dcef9069p+0, 0x1.d072d4a07897cp+0,
    0x1.d5818dcfba487p+0, 0x1.da9e603db3285p+0, 0x1.dfc97337b9b5fp+0, 0x1.e502ee78b3ff6p+0,
    0x1.ea4afa2a490dap+0, 0x1.efa1bee615a27p+0, 0x1.f50765b6e4540p+0, 0x1.fa7c1819e90d8p+0
};

const double cogitar_fast_f32_log_inv[65] = {
    0x1.0000000000000p+0, 0x1.f81f81f81f820p-1, 0x1.f07c1f07c1f08p-1, 0x1.e9131abf0b767p-1,
    0x1.e1e1e1e1e1e1ep-1, 0x1.dae6076b981dbp-1, 0x1.d41d41d41d41dp-1, 0x1.cd85689039b0bp-1,
    0x1.c71c71c71c71cp-1, 0x1.c0e070381c0e0p-1, 0x1.bacf914c1bad0p-1, 0x1.b4e81b4e81b4fp-1,
    0x1.af286bca1af28p-1, 0x1.a98ef606a63bep-1, 0x1.a41a41a41a41ap-1, 0x1.9ec8e951033d9p-1,
    0x1.999999999999ap-1, 0x1.948b0fcd6e9e0p-1, 0x1.8f9c18f9c18fap-1, 0x1.8acb90f6bf3aap-1,
    0x1.8618618618618p-1, 0x1.8181818181818p-1, 0x1.7d05f417d05f4p-1, 0x1.78a4c8178a4c8p-1,
    0x1.745d1745d1746p-1, 0x1.702e05c0b8170p-1, 0x1.6c16c16c16c17p-1, 0x1.6816816816817p-1,
    0x1.642c8590b2164p-1, 0x1.6058160581606p-1, 0x1.5c9882b931057p-1, 0x1.58ed2308158edp-1,
    0x1.5555555555555p-1, 0x1.51d07eae2f815p-1, 0x1.4e5e0a72f0539p-1, 0x1.4afd6a052bf5bp-1,
    0x1.47ae147ae147bp-1, 0x1.446f86562d9fbp-1, 0x1.4141414141414p-1, 0x1.3e22cbce4a902p-1,
    0x1.3b13b13b13b14p-1, 0x1.3813813813814p-1, 0x1.3521cfb2b78c1p-1, 0x1.323e34a2b10bfp-1,
    0x1.2f684bda12f68p-1, 0x1.2c9fb4d812ca0p-1, 0x1.29e4129e4129ep-1, 0x1.27350b8812735p-1,
    0x1.2492492492492p-1, 0x1.21fb78121fb78p-1, 0x1.1f7047dc11f70p-1, 0x1.1cf06ada2811dp-1,
    0x1.1a7b9611a7b96p-1, 0x1.1811811811812p-1, 0x1.15b1e5f75270dp-1, 0x1.135c81135c811p-1,
    0x1.1111111111111p-1, 0x1.0ecf56be69c90p-1, 0x1.0c9714fbcda3bp-1, 0x1.0a6810a6810a7p-1,
    0x1.0842108421084p-1, 0x1.0624dd2f1a9fcp-1, 0x1.0410410410410p-1, 0x1.0204081020408p-1,
    0x1.0000000000000p-1
};

const double cogitar_fast_f32_log_val[65] = {
    0x0.0p+0, 0x1.fc0a8b0fc03e4p-7, 0x1.f829b0e783300p-6, 0x1.77458f632dcfcp-5,
    0x1.f0a30c01162a6p-5, 0x1.341d7961bd1d1p-4, 0x1.6f0d28ae56b4cp-4, 0x1.a926d3a4ad563p-4,
    0x1.e27076e2af2e6p-4, 0x1.0d77e7cd08e59p-3, 0x1.29552f81ff523p-3, 0x1.44d2b6ccb7d1ep-3,
    0x1.5ff3070a793d4p-3, 0x1.7ab890210d909p-3, 0x1.9525a9cf456b4p-3, 0x1.af3c94e80bff3p-3,
    0x1.c8ff7c79a9a22p-3, 0x1.e27076e2af2e6p-3, 0x1.fb9186d5e3e2bp-3, 0x1.0a324e27390e3p-2,
    0x1.1675cababa60ep-2, 0x1.22941fbcf7966p-2, 0x1.2e8e2bae11d31p-2, 0x1.3a64c556945eap-2,
    0x1.4618bc21c5ec2p-2, 0x1.51aad872df82dp-2, 0x1.5d1bdbf5809cap-2, 0x1.686c81e9b14afp-2,
    0x1.739d7f6bbd007p-2, 0x1.7eaf83b82afc3p-2, 0x1.89a3386c1425bp-2, 0x1.947941c2116fbp-2,
    0x1.9f323ecbf984cp-2, 0x1.a9cec9a9a084ap-2, 0x1.b44f77bcc8f63p-2, 0x1.beb4d9da71b7cp-2,
    0x1.c8ff7c79a9a22p-2, 0x1.d32fe7e00ebd5p-2, 0x1.dd46a04c1c4a1p-2, 0x1.e744261d68788p-2,
    0x1.f128f5faf06edp-2, 0x1.faf588f78f31fp-2, 0x1.02552a5a5d0ffp-1, 0x1.0723e5c1cdf40p-1,
    0x1.0be72e4252a83p-1, 0x1.109f39e2d4c97p-1, 0x1.154c3d2f4d5eap-1, 0x1.19ee6b467c96fp-1,
    0x1.1e85f5e7040d0p-1, 0x1.23130d7bebf43p-1, 0x1.2795e1289b11bp-1, 0x1.2c0e9ed448e8cp-1,
    0x1.307d7334f10bep-1, 0x1.34e289d9ce1d3p-1, 0x1.393e0d3562a1ap-1, 0x1.3d9026a7156fbp-1,
    0x1.41d8fe84672aep-1, 0x1.4618bc21c5ec2p-1, 0x1.4a4f85db03ebbp-1, 0x1.4e7d811b75bb1p-1,
    0x1.52a2d265bc5abp-1, 0x1.56bf9d5b3f399p-1, 0x1.5ad404c359f2dp-1, 0x1.5ee02a9241675p-1,
    0x1.62e42fefa39efp-1
};

// Reciprocals and natural logs at bin centres c[i] = f_from_bits(0x3f360000 + (i << 16)) on
// [0.708984375, 1.41796875), with c[74] = 1.0f exact so inputs near 1 avoid cancellation.
const float cogitar_fast_f32_log_inv_f32[128] = {
    0x1.681682p+0f, 0x1.661ec6p+0f, 0x1.642c86p+0f, 0x1.623fa8p+0f,
    0x1.605816p+0f, 0x1.5e75bcp+0f, 0x1.5c9882p+0f, 0x1.5ac056p+0f,
    0x1.58ed24p+0f, 0x1.571ed4p+0f, 0x1.555556p+0f, 0x1.539094p+0f,
    0x1.51d07ep+0f, 0x1.501502p+0f, 0x1.4e5e0ap+0f, 0x1.4cab88p+0f,
    0x1.4afd6ap+0f, 0x1.49539ep+0f, 0x1.47ae14p+0f, 0x1.460cbcp+0f,
    0x1.446f86p+0f, 0x1.42d662p+0f, 0x1.414142p+0f, 0x1.3fb014p+0f,
    0x1.3e22ccp+0f, 0x1.3c995ap+0f, 0x1.3b13b2p+0f, 0x1.3991c2p+0f,
    0x1.381382p+0f, 0x1.3698e0p+0f, 0x1.3521d0p+0f, 0x1.33ae46p+0f,
    0x1.323e34p+0f, 0x1.30d190p+0f, 0x1.2f684cp+0f, 0x1.2e025cp+0f,
    0x1.2c9fb4p+0f, 0x1.2b404ap+0f, 0x1.29e412p+0f, 0x1.288b02p+0f,
    0x1.27350cp+0f, 0x1.25e228p+0f, 0x1.24924ap+0f, 0x1.234568p+0f,
    0x1.21fb78p+0f, 0x1.20b470p+0f, 0x1.1f7048p+0f, 0x1.1e2ef4p+0f,
    0x1.1cf06ap+0f, 0x1.1bb4a4p+0f, 0x1.1a7b96p+0f, 0x1.194538p+0f,
    0x1.181182p+0f, 0x1.16e068p+0f, 0x1.15b1e6p+0f, 0x1.1485f0p+0f,
    0x1.135c82p+0f, 0x1.12358ep+0f, 0x1.111112p+0f, 0x1.0fef02p+0f,
    0x1.0ecf56p+0f, 0x1.0db20ap+0f, 0x1.0c9714p+0f, 0x1.0b7e6ep+0f,
    0x1.0a6810p+0f, 0x1.0953f4p+0f, 0x1.084210p+0f, 0x1.073260p+0f,
    0x1.0624dep+0f, 0x1.051980p+0f, 0x1.041042p+0f, 0x1.03091cp+0f,
    0x1.020408p+0f, 0x1.010102p+0f, 0x1.000000p+0f, 0x1.fc07f0p-1f,
    0x1.f81f82p-1f, 0x1.f4465ap-1f, 0x1.f07c20p-1f, 0x1.ecc07cp-1f,
    0x1.e9131ap-1f, 0x1.e573acp-1f, 0x1.e1e1e2p-1f, 0x1.de5d6ep-1f,
    0x1.dae608p-1f, 0x1.d77b66p-1f, 0x1.d41d42p-1f, 0x1.d0cb58p-1f,
    0x1.cd8568p-1f, 0x1.ca4b30p-1f, 0x1.c71c72p-1f, 0x1.c3f8f0p-1f,
    0x1.c0e070p-1f, 0x1.bdd2b8p-1f, 0x1.bacf92p-1f, 0x1.b7d6c4p-1f,
    0x1.b4e81cp-1f, 0x1.b20364p-1f, 0x1.af286cp-1f, 0x1.ac5702p-1f,
    0x1.a98ef6p-1f, 0x1.a6d01ap-1f, 0x1.a41a42p-1f, 0x1.a16d40p-1f,
    0x1.9ec8eap-1f, 0x1.9c2d14p-1f, 0x1.99999ap-1f, 0x1.970e50p-1f,
    0x1.948b10p-1f, 0x1.920fb4p-1f, 0x1.8f9c18p-1f, 0x1.8d3018p-1f,
    0x1.8acb90p-1f, 0x1.886e60p-1f, 0x1.861862p-1f, 0x1.83c978p-1f,
    0x1.818182p-1f, 0x1.7f4060p-1f, 0x1.7d05f4p-1f, 0x1.7ad220p-1f,
    0x1.78a4c8p-1f, 0x1.767dcep-1f, 0x1.745d18p-1f, 0x1.724288p-1f,
    0x1.702e06p-1f, 0x1.6e1f76p-1f, 0x1.6c16c2p-1f, 0x1.6a13cep-1f
};

const float cogitar_fast_f32_log_val_f32[128] = {
    -0x1.5d5bdep-2f, -0x1.57bf76p-2f, -0x1.522ae0p-2f, -0x1.4c9e0ap-2f,
    -0x1.4718dcp-2f, -0x1.419b42p-2f, -0x1.3c2528p-2f, -0x1.36b678p-2f,
    -0x1.314f1ep-2f, -0x1.2bef08p-2f, -0x1.269622p-2f, -0x1.214456p-2f,
    -0x1.1bf996p-2f, -0x1.16b5ccp-2f, -0x1.1178e8p-2f, -0x1.0c42d6p-2f,
    -0x1.071386p-2f, -0x1.01eae6p-2f, -0x1.f991c6p-3f, -0x1.ef5adep-3f,
    -0x1.e530f0p-3f, -0x1.db13dcp-3f, -0x1.d10380p-3f, -0x1.c6ffbcp-3f,
    -0x1.bd0874p-3f, -0x1.b31d86p-3f, -0x1.a93ed4p-3f, -0x1.9f6c40p-3f,
    -0x1.95a5aep-3f, -0x1.8beafep-3f, -0x1.823c16p-3f, -0x1.7898d8p-3f,
    -0x1.6f0128p-3f, -0x1.6574ecp-3f, -0x1.5bf406p-3f, -0x1.527e5ep-3f,
    -0x1.4913d8p-3f, -0x1.3fb45ap-3f, -0x1.365fccp-3f, -0x1.2d1610p-3f,
    -0x1.23d712p-3f, -0x1.1aa2b8p-3f, -0x1.1178e8p-3f, -0x1.08598cp-3f,
    -0x1.fe8914p-4f, -0x1.ec7398p-4f, -0x1.da7276p-4f, -0x1.c88580p-4f,
    -0x1.b6ac88p-4f, -0x1.a4e764p-4f, -0x1.9335e6p-4f, -0x1.8197e2p-4f,
    -0x1.700d30p-4f, -0x1.5e95a4p-4f, -0x1.4d3116p-4f, -0x1.3bdf5ap-4f,
    -0x1.2aa04ap-4f, -0x1.1973bep-4f, -0x1.08598cp-4f, -0x1.eea31cp-5f,
    -0x1.ccb73cp-5f, -0x1.aaef2ep-5f, -0x1.894aa2p-5f, -0x1.67c950p-5f,
    -0x1.466aeep-5f, -0x1.252f32p-5f, -0x1.0415d8p-5f, -0x1.c63d2ep-6f,
    -0x1.849252p-6f, -0x1.432a92p-6f, -0x1.020566p-6f, -0x1.82448ap-7f,
    -0x1.010158p-7f, -0x1.008056p-8f, 0x0.0p+0f, 0x1.fe02a6p-8f,
    0x1.fc0a8cp-7f, 0x1.7b91b0p-6f, 0x1.f829b0p-6f, 0x1.39e87cp-5f,
    0x1.774590p-5f, 0x1.b42dd8p-5f, 0x1.f0a30cp-5f, 0x1.16536ep-4f,
    0x1.341d7ap-4f, 0x1.51b074p-4f, 0x1.6f0d28p-4f, 0x1.8c345ep-4f,
    0x1.a926d4p-4f, 0x1.c5e548p-4f, 0x1.e27076p-4f, 0x1.fec914p-4f,
    0x1.0d77e8p-3f, 0x1.1b72aep-3f, 0x1.295530p-3f, 0x1.371fc2p-3f,
    0x1.44d2b6p-3f, 0x1.526e5ep-3f, 0x1.5ff308p-3f, 0x1.6d60fep-3f,
    0x1.7ab890p-3f, 0x1.87fa06p-3f, 0x1.9525aap-3f, 0x1.a23bc2p-3f,
    0x1.af3c94p-3f, 0x1.bc2868p-3f, 0x1.c8ff7cp-3f, 0x1.d5c216p-3f,
    0x1.e27076p-3f, 0x1.ef0adcp-3f, 0x1.fb9186p-3f, 0x1.04025ap-2f,
    0x1.0a324ep-2f, 0x1.1058c0p-2f, 0x1.1675cap-2f, 0x1.1c898cp-2f,
    0x1.229420p-2f, 0x1.2895a2p-2f, 0x1.2e8e2cp-2f, 0x1.347ddap-2f,
    0x1.3a64c6p-2f, 0x1.404308p-2f, 0x1.4618bcp-2f, 0x1.4be5fap-2f,
    0x1.51aad8p-2f, 0x1.576772p-2f, 0x1.5d1bdcp-2f, 0x1.62c830p-2f
};

#define HX_FAST_WIDTH 1
#include "fast_f32_entry.h"
