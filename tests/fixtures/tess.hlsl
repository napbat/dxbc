// A hull, domain and geometry shader of one tessellation pipeline.
struct ControlPoint { float4 position : POSITION; };
struct PatchConstants { float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; };
struct DomainOut { float4 position : SV_Position; };

PatchConstants constants(InputPatch<ControlPoint, 3> patch)
{
    PatchConstants output;
    output.edges[0] = 2.0;
    output.edges[1] = 2.0;
    output.edges[2] = 2.0;
    output.inside = 2.0;
    return output;
}

[domain("tri")]
[partitioning("integer")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(3)]
[patchconstantfunc("constants")]
ControlPoint hull_main(InputPatch<ControlPoint, 3> patch, uint id : SV_OutputControlPointID)
{
    return patch[id];
}

[domain("tri")]
DomainOut domain_main(PatchConstants constants, float3 uvw : SV_DomainLocation,
                      const OutputPatch<ControlPoint, 3> patch)
{
    DomainOut output;
    output.position = patch[0].position * uvw.x + patch[1].position * uvw.y
        + patch[2].position * uvw.z;
    return output;
}

[maxvertexcount(3)]
void geometry_main(triangle DomainOut input[3], inout TriangleStream<DomainOut> stream)
{
    for (uint i = 0; i < 3; ++i) {
        stream.Append(input[i]);
    }
}
