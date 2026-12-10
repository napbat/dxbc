// A library of one ray-generation shader, for the RDAT chunk.
RaytracingAccelerationStructure scene : register(t0);
RWTexture2D<float4> target : register(u0);

struct Payload { float4 color; };

[shader("raygeneration")]
void generate()
{
    RayDesc ray;
    ray.Origin = float3(0, 0, 0);
    ray.Direction = float3(0, 0, 1);
    ray.TMin = 0.0;
    ray.TMax = 1000.0;
    Payload payload = { float4(0, 0, 0, 0) };
    TraceRay(scene, RAY_FLAG_NONE, 0xFF, 0, 1, 0, ray, payload);
    target[DispatchRaysIndex().xy] = payload.color;
}
