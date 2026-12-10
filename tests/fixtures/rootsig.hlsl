// A pixel shader with a root signature, for the RTS0 chunk.
#define ROOT "RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT), CBV(b0), DescriptorTable(SRV(t0, numDescriptors = 2), visibility = SHADER_VISIBILITY_PIXEL), StaticSampler(s0, filter = FILTER_MIN_MAG_MIP_LINEAR)"
Texture2D tex : register(t0);
SamplerState samp : register(s0);
cbuffer Params : register(b0) { float4 tint; };

[RootSignature(ROOT)]
float4 main(float2 uv : TEXCOORD0) : SV_Target
{
    return tex.Sample(samp, uv) * tint;
}
