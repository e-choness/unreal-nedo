#include "NeDOSolver.h"

#include "ClothPhysicalMeshData.h"
#include "DataDrivenShaderPlatformInfo.h"
#include "GlobalShader.h"
#include "GPUProfiler.h"
#include "ProfilingDebugging/RealtimeGPUProfiler.h"
#include "HAL/IConsoleManager.h"
#include "Misc/CoreDelegates.h"
#include "NeDOClothConfig.h"
#include "RHIGPUReadback.h"
#include "RenderGraphBuilder.h"
#include "RenderGraphUtils.h"
#include "RenderingThread.h"
#include "ShaderParameterStruct.h"

#include "NeDOWeights.inl"

DEFINE_LOG_CATEGORY(LogNeDO);

namespace
{
constexpr uint32 Block = 8;              // vertices per group in the network passes (BLOCK in NeDO.usf)
constexpr uint32 Width = 96;
constexpr uint32 StateStride = 13;       // float4s of state a vertex (STATE_STRIDE)
const float MaxLog = FMath::Loge(.5f * .85f * .02f); // DAT's single-step radius for its default query radius and gamma

TAutoConsoleVariable<int32> CVarIterations(TEXT("nedo.Iterations"), 0, TEXT("NeDO: iterations a substep for every cloth; 0 keeps each cloth's own."));
DECLARE_GPU_STAT_NAMED(NeDOCloth, TEXT("NeDO cloth"));
TAutoConsoleVariable<int32> CVarLog(TEXT("nedo.Log"), 0, TEXT("NeDO: 1 logs each frame's batch."));

/** NeDO.usf's FCloth. */
struct FGPUCloth
{
	uint32 First, Count, Valid, FirstBlock;
	uint32 Blocks, Iterations, Flags, FirstShape;
	uint32 Shapes; float Mu, Bulk, Slope;
	float Gravity, Thickness, ContactK, Friction;
	float FrictionEps, Drag, MaxDistanceK, MaxLog;
	FVector3f Wind; float InitialLog;
};
static_assert(sizeof(FGPUCloth) == 96, "FGPUCloth must match NeDO.usf");

BEGIN_SHADER_PARAMETER_STRUCT(FNeDOParameters, )
	SHADER_PARAMETER(uint32, NumVertices)
	SHADER_PARAMETER(float, Dt)
	SHADER_PARAMETER(float, Alpha)
	SHADER_PARAMETER(float, AlphaBefore)
	SHADER_PARAMETER(uint32, Iteration)
	SHADER_PARAMETER(uint32, FirstSubstep)
	SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FCloth>, Cloths)
	SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint4>, VertexInfo)
	SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float4>, VertexData)
	SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint>, Items)
	SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint4>, Faces)
	SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float4>, FaceDm)
	SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint4>, Hinges)
	SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float2>, HingeWeight)
	SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float4>, Anim)
	SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float4>, Shapes)
	SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<float>, Weights)
	SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<float4>, State)
	SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<float>, Hidden)
	SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<float>, Pool)
	SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<float4>, ClothState)
	SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<float4>, Output)
END_SHADER_PARAMETER_STRUCT()

#define NEDO_SHADER(Name) \
	class F##Name : public FGlobalShader \
	{ \
	public: \
		DECLARE_GLOBAL_SHADER(F##Name); \
		SHADER_USE_PARAMETER_STRUCT(F##Name, FGlobalShader); \
		using FParameters = FNeDOParameters; \
		static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& P) { return IsFeatureLevelSupported(P.Platform, ERHIFeatureLevel::SM5); } \
	}; \
	IMPLEMENT_GLOBAL_SHADER(F##Name, "/Plugin/NeDO/Private/NeDO.usf", #Name, SF_Compute);

NEDO_SHADER(PredictCS)
NEDO_SHADER(GradientCS)
NEDO_SHADER(StatsCS)
NEDO_SHADER(EncodeCS)
NEDO_SHADER(UpdateCS)
NEDO_SHADER(FinishCS)
NEDO_SHADER(ApplyCS)
NEDO_SHADER(EndStepCS)
NEDO_SHADER(OutputCS)

uint32 FloatBits(float F) { uint32 U; FMemory::Memcpy(&U, &F, 4); return U; }
}

FNeDOMaterial FNeDOMaterial::From(const UNeDOClothConfig& Config, float GravityScale)
{
	FNeDOMaterial M;
	M.Mu = Config.StretchStiffness;
	M.Bulk = Config.AreaStiffness + Config.StretchStiffness;
	M.Slope = (M.Bulk * (1e-10f - 1.f) - M.Mu) / 2e-10f;
	M.Gravity = 9.81f * GravityScale;
	M.Thickness = Config.CollisionThickness * .01f;
	M.ContactK = Config.ContactStiffness;
	M.Friction = Config.Friction;
	M.Drag = Config.Drag;
	M.MaxDistanceK = Config.MaxDistanceStiffness;
	M.Iterations = Config.Iterations;
	M.SubstepRate = Config.SubstepRate;
	return M;
}

TSharedRef<FNeDOModel> FNeDOModel::Build(const FClothPhysicalMeshData& Mesh, const FVector3f& Centre, float Density, float BendingStiffness, float PinDistance)
{
	TSharedRef<FNeDOModel> M = MakeShared<FNeDOModel>();
	const int32 N = Mesh.Vertices.Num();
	M->Vertices = N;
	TArray<FVector3f> Rest;
	Rest.SetNumUninitialized(N);
	for (int32 I = 0; I < N; ++I) { const FVector3f P = Mesh.Vertices[I] - Centre; Rest[I] = FVector3f(P.X, P.Z, P.Y) * .01f; }

	const FPointWeightMap* Distances = Mesh.FindWeightMap(EWeightMapTargetCommon::MaxDistance);
	M->Mass.Init(0, N);
	M->MaxDistance.SetNumUninitialized(N);
	M->Pinned.SetNumUninitialized(N);
	for (int32 I = 0; I < N; ++I)
	{
		const float D = Distances && Distances->Values.IsValidIndex(I) ? Distances->Values[I] : 0.f;
		M->Pinned[I] = D <= PinDistance;
		M->MaxDistance[I] = D * .01f;
	}

	// Triangles with their rest shape (ModelBuilder._build_geometry). Degenerate ones are left out, and slivers too: a
	// triangle whose area is tiny beside its longest edge has a near-singular rest shape and forces without bound.
	TArray<TArray<uint32>> VertexFaces;
	VertexFaces.SetNum(N);
	TMap<uint64, TArray<TPair<int32, uint32>, TInlineAllocator<2>>> Edges;
	for (int32 T = 0; T + 2 < Mesh.Indices.Num(); T += 3)
	{
		const uint32 I = Mesh.Indices[T], J = Mesh.Indices[T + 1], K = Mesh.Indices[T + 2];
		const FVector3f First = Rest[J] - Rest[I], Second = Rest[K] - Rest[I], Cross = First ^ Second;
		const float Area = .5f * Cross.Size();
		const float Longest = FMath::Max3(First.SizeSquared(), Second.SizeSquared(), (Rest[K] - Rest[J]).SizeSquared());
		if (Area <= 1e-12f || Area < .02f * Longest) continue;
		const FVector3f B0 = First.GetSafeNormal(), B1 = (Cross.GetSafeNormal() ^ B0).GetSafeNormal();
		// dm = [[b0.e1, b0.e2], [b1.e1, b1.e2]], stored as its inverse
		const float A = B0 | First, B = B0 | Second, C = B1 | First, D = B1 | Second, Det = A * D - B * C;
		const int32 Face = M->Faces.Add(FUintVector4(I, J, K, FloatBits(Area)));
		M->FaceDm.Add(FVector4f(D / Det, -C / Det, -B / Det, A / Det)); // inv00, inv10, inv01, inv11
		const uint32 Corners[3] = { I, J, K };
		for (int32 Corner = 0; Corner < 3; ++Corner)
		{
			VertexFaces[Corners[Corner]].Add(uint32(Face) << 2 | Corner);
			M->Mass[Corners[Corner]] += Density * Area / 3.f;
			const uint32 P = Corners[Corner], Q = Corners[(Corner + 1) % 3];
			Edges.FindOrAdd(uint64(FMath::Min(P, Q)) << 32 | FMath::Max(P, Q)).Add(TPair<int32, uint32>(Face, Corners[(Corner + 2) % 3]));
		}
	}
	for (int32 I = 0; I < N; ++I) if (M->Mass[I] <= 0) M->Pinned[I] = true; // in no triangle: nothing to simulate
	if (UE_LOG_ACTIVE(LogNeDO, Verbose))
	{
		float Lightest = TNumericLimits<float>::Max(), Shortest = TNumericLimits<float>::Max();
		int32 Pins = 0;
		for (int32 I = 0; I < N; ++I) { Pins += M->Pinned[I]; if (M->Mass[I] > 0) Lightest = FMath::Min(Lightest, M->Mass[I]); }
		for (const FUintVector4& F : M->Faces) for (int32 C = 0; C < 3; ++C) Shortest = FMath::Min(Shortest, (Rest[F[C]] - Rest[F[(C + 1) % 3]]).Size());
		UE_LOG(LogNeDO, Verbose, TEXT("NeDO model: %d vertices, %d pinned, %d of %d triangles, shortest edge %.2f mm, lightest point %.3g g"), N, Pins, M->Faces.Num(), Mesh.Indices.Num() / 3, Shortest * 1000, Lightest * 1000);
	}

	// Hinges on edges shared by two triangles, and the mesh graph the network averages over (itself included).
	TArray<TArray<uint32>> VertexHinges, Neighbours;
	VertexHinges.SetNum(N);
	Neighbours.SetNum(N);
	for (int32 I = 0; I < N; ++I) Neighbours[I].Add(I);
	for (const auto& E : Edges)
	{
		const uint32 I = uint32(E.Key >> 32), J = uint32(E.Key & 0xffffffff);
		Neighbours[I].Add(J);
		Neighbours[J].Add(I);
		if (E.Value.Num() != 2) continue;
		const int32 Hinge = M->Hinges.Add(FUintVector4(E.Value[0].Value, E.Value[1].Value, I, J));
		// NeDO bends towards flat; a mesh that is drawn folded (a hem, a towel's two faces) bends towards its fold, as in Chaos.
		const FVector3f X0 = Rest[E.Value[0].Value], X1 = Rest[E.Value[1].Value], X2 = Rest[I], X3 = Rest[J];
		const FVector3f N1 = ((X2 - X0) ^ (X3 - X0)).GetSafeNormal(), N2 = ((X3 - X1) ^ (X2 - X1)).GetSafeNormal(), Tangent = (X3 - X2).GetSafeNormal();
		M->HingeWeight.Add(FVector2f(BendingStiffness * (X3 - X2).Size(), FMath::Atan2(Tangent | (N1 ^ N2), N1 | N2)));
		const uint32 Corners[4] = { E.Value[0].Value, E.Value[1].Value, I, J };
		for (uint32 Slot = 0; Slot < 4; ++Slot) VertexHinges[Corners[Slot]].Add(uint32(Hinge) << 2 | Slot);
	}
	auto Pack = [N](const TArray<TArray<uint32>>& Lists, TArray<uint32>& Start, TArray<uint32>& Items)
	{
		Start.SetNumUninitialized(N + 1);
		for (int32 I = 0; I < N; ++I) { Start[I] = Items.Num(); Items.Append(Lists[I]); }
		Start[N] = Items.Num();
	};
	Pack(VertexFaces, M->FaceStart, M->FaceItems);
	Pack(VertexHinges, M->HingeStart, M->HingeItems);
	Pack(Neighbours, M->GraphStart, M->GraphItems);
	return M;
}

FNeDOCloth::FNeDOCloth(TSharedRef<const FNeDOModel> InModel, const FVector& InOrigin)
	: Model(InModel), Origin(InOrigin), Id([] { static std::atomic<uint32> Next{ 1 }; return Next++; }())
{
}

void FNeDOCloth::Submit(FNeDOFrame&& Frame)
{
	FScopeLock Scope(&Lock);
	if (Pending && Pending->bReset) Frame.bReset = true; // a reset not yet seen by the GPU must not be lost
	Pending = MoveTemp(Frame);
}

bool FNeDOCloth::Latest(FNeDOResult& Out) const
{
	FScopeLock Scope(&Lock);
	if (!bHasResult) return false;
	Out = Result;
	return true;
}

/** The render thread's side: the packed buffers of every cloth, and the step. */
class FNeDOGPU
{
public:
	struct FEntry
	{
		TSharedPtr<FNeDOCloth, ESPMode::ThreadSafe> Cloth;
		TOptional<FNeDOFrame> Frame;
	};

	void Run(FRHICommandListImmediate& RHICmdList, TArray<FEntry>&& Entries, bool bLayout, uint64 FrameNumber);

private:
	struct FSlot
	{
		uint32 Id = 0;
		uint32 First = 0, Count = 0, Valid = 0, FirstFace = 0, FirstHinge = 0;
		bool bNew = true;
		TArray<FVector3f> LastAnim;
		TArray<FNeDOShape> LastShapes;
	};
	struct FReadback
	{
		TUniquePtr<FRHIGPUBufferReadback> Buffer;
		bool bBusy = false;
		uint64 Frame = 0;
		uint32 Bytes = 0;
		struct FPart { TWeakPtr<FNeDOCloth, ESPMode::ThreadSafe> Cloth; uint32 First, Valid; FTransform Reference; };
		TArray<FPart> Parts;
	};

	void Collect();
	void Layout(FRDGBuilder& Graph, const TArray<FEntry>& Entries);

	TArray<FSlot> Slots;
	uint32 NumVertices = 0, NumBlocks = 0;
	TRefCountPtr<FRDGPooledBuffer> Weights, VertexInfo, VertexData, Items, Faces, FaceDm, Hinges, HingeWeight, State, ClothState;
	FReadback Ring[4];
};

void FNeDOGPU::Collect()
{
	for (FReadback& R : Ring)
	{
		if (!R.bBusy || !R.Buffer->IsReady()) continue;
		const FVector4f* Data = static_cast<const FVector4f*>(R.Buffer->Lock(R.Bytes));
		for (const FReadback::FPart& Part : R.Parts)
		{
			const TSharedPtr<FNeDOCloth, ESPMode::ThreadSafe> Cloth = Part.Cloth.Pin();
			if (!Cloth) continue;
			FScopeLock Scope(&Cloth->Lock);
			if (Cloth->bHasResult && Cloth->Result.Frame > R.Frame) continue;
			FNeDOResult& Out = Cloth->Result;
			Out.Positions.SetNumUninitialized(Part.Valid);
			Out.Normals.SetNumUninitialized(Part.Valid);
			for (uint32 I = 0; I < Part.Valid; ++I)
			{
				const FVector4f& P = Data[(Part.First + I) * 2], & N = Data[(Part.First + I) * 2 + 1];
				Out.Positions[I] = FVector3f(P.X, P.Y, P.Z);
				Out.Normals[I] = FVector3f(N.X, N.Y, N.Z);
			}
			Out.Reference = Part.Reference;
			Out.Frame = R.Frame;
			Cloth->bHasResult = true;
		}
		R.Buffer->Unlock();
		R.bBusy = false;
	}
}

/** Packs every cloth's model into the static buffers, and carries the state of the cloths that stay over. */
void FNeDOGPU::Layout(FRDGBuilder& Graph, const TArray<FEntry>& Entries)
{
	TArray<FSlot> Old = MoveTemp(Slots);
	Slots.Reset();
	TArray<FUintVector4> Info;
	TArray<FVector4f> Data, Dm;
	TArray<uint32> FaceItems, HingeItems, GraphItems;
	TArray<FUintVector4> AllFaces, AllHinges;
	TArray<FVector2f> AllHingeWeights;
	NumVertices = 0;
	for (int32 C = 0; C < Entries.Num(); ++C)
	{
		const FNeDOModel& M = *Entries[C].Cloth->Model;
		FSlot& S = Slots.AddDefaulted_GetRef();
		S.Id = Entries[C].Cloth->Id;
		S.First = NumVertices;
		S.Valid = M.Vertices;
		S.Count = FMath::DivideAndRoundUp<uint32>(FMath::Max(M.Vertices, 1), Block) * Block;
		S.FirstFace = AllFaces.Num();
		S.FirstHinge = AllHinges.Num();
		for (const FUintVector4& F : M.Faces) AllFaces.Add(FUintVector4(F.X + S.First, F.Y + S.First, F.Z + S.First, F.W));
		AllHinges.Reserve(AllHinges.Num() + M.Hinges.Num());
		for (const FUintVector4& H : M.Hinges) AllHinges.Add(FUintVector4(H.X + S.First, H.Y + S.First, H.Z + S.First, H.W + S.First));
		Dm.Append(M.FaceDm);
		AllHingeWeights.Append(M.HingeWeight);
		for (uint32 V = 0; V < S.Count; ++V)
		{
			const bool bValid = V < S.Valid;
			Info.Add(FUintVector4(uint32(C) | (bValid ? 1u << 30 : 0) | (bValid && M.Pinned[V] ? 1u << 31 : 0), FaceItems.Num(), HingeItems.Num(), GraphItems.Num()));
			Data.Add(bValid ? FVector4f(M.Mass[V], M.MaxDistance[V], 0, 0) : FVector4f::Zero());
			if (!bValid) continue;
			for (uint32 I = M.FaceStart[V]; I < M.FaceStart[V + 1]; ++I) FaceItems.Add(M.FaceItems[I] + (S.FirstFace << 2));
			for (uint32 I = M.HingeStart[V]; I < M.HingeStart[V + 1]; ++I) HingeItems.Add(M.HingeItems[I] + (S.FirstHinge << 2));
			for (uint32 I = M.GraphStart[V]; I < M.GraphStart[V + 1]; ++I) GraphItems.Add(M.GraphItems[I] + S.First);
		}
		NumVertices += S.Count;
		if (const FSlot* Before = Old.FindByPredicate([&S](const FSlot& O) { return O.Id == S.Id; }))
		{
			S.bNew = Before->bNew;
			S.LastAnim = Before->LastAnim;
			S.LastShapes = Before->LastShapes;
		}
	}
	NumBlocks = NumVertices / Block;
	Info.Add(FUintVector4(0, FaceItems.Num(), HingeItems.Num(), GraphItems.Num()));
	// One buffer of lists: faces, then hinges, then neighbours; each vertex's ranges end where the next one's start.
	const uint32 HingeBase = FaceItems.Num(), GraphBase = HingeBase + HingeItems.Num();
	for (FUintVector4& I : Info) { I.Z += HingeBase; I.W += GraphBase; }
	TArray<uint32> AllItems = MoveTemp(FaceItems);
	AllItems.Append(HingeItems);
	AllItems.Append(GraphItems);

	auto Upload = [&Graph](TRefCountPtr<FRDGPooledBuffer>& Out, const TCHAR* Name, uint32 Stride, uint32 Count, const void* Source)
	{
		static const uint32 Zero[4] = {};
		const FRDGBufferRef B = CreateStructuredBuffer(Graph, Name, Stride, FMath::Max(Count, 1u), Count ? Source : Zero, FMath::Max(Count, 1u) * Stride);
		Out = Graph.ConvertToExternalBuffer(B);
	};
	Upload(VertexInfo, TEXT("NeDO.VertexInfo"), 16, Info.Num(), Info.GetData());
	Upload(VertexData, TEXT("NeDO.VertexData"), 16, Data.Num(), Data.GetData());
	Upload(Items, TEXT("NeDO.Items"), 4, AllItems.Num(), AllItems.GetData());
	Upload(Faces, TEXT("NeDO.Faces"), 16, AllFaces.Num(), AllFaces.GetData());
	Upload(FaceDm, TEXT("NeDO.FaceDm"), 16, Dm.Num(), Dm.GetData());
	Upload(Hinges, TEXT("NeDO.Hinges"), 16, AllHinges.Num(), AllHinges.GetData());
	Upload(HingeWeight, TEXT("NeDO.HingeWeight"), 8, AllHingeWeights.Num(), AllHingeWeights.GetData());

	// The state of cloths that stay over moves to their new place; new cloths start from their animation.
	const FRDGBufferRef NewState = Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(16, FMath::Max(NumVertices, Block) * StateStride), TEXT("NeDO.State"));
	const FRDGBufferRef NewClothState = Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(16, FMath::Max(Slots.Num(), 1) * 2), TEXT("NeDO.ClothState"));
	AddClearUAVPass(Graph, Graph.CreateUAV(NewState), 0u);
	AddClearUAVPass(Graph, Graph.CreateUAV(NewClothState), 0u);
	if (State)
	{
		const FRDGBufferRef OldState = Graph.RegisterExternalBuffer(State), OldClothState = Graph.RegisterExternalBuffer(ClothState);
		for (int32 C = 0; C < Slots.Num(); ++C)
		{
			const int32 Was = Old.IndexOfByPredicate([&](const FSlot& O) { return O.Id == Slots[C].Id; });
			if (Was == INDEX_NONE) continue;
			AddCopyBufferPass(Graph, NewState, uint64(Slots[C].First) * StateStride * 16, OldState, uint64(Old[Was].First) * StateStride * 16, uint64(Slots[C].Count) * StateStride * 16);
			AddCopyBufferPass(Graph, NewClothState, uint64(C) * 32, OldClothState, uint64(Was) * 32, 32);
		}
	}
	State = Graph.ConvertToExternalBuffer(NewState);
	ClothState = Graph.ConvertToExternalBuffer(NewClothState);
	UE_LOG(LogNeDO, Log, TEXT("NeDO: %d cloths, %u vertices (%u blocks), %d triangles, %d hinges"), Slots.Num(), NumVertices, NumBlocks, AllFaces.Num(), AllHinges.Num());
}

void FNeDOGPU::Run(FRHICommandListImmediate& RHICmdList, TArray<FEntry>&& Entries, bool bLayout, uint64 FrameNumber)
{
	Collect();
	if (Entries.IsEmpty())
	{
		Slots.Reset();
		NumVertices = NumBlocks = 0;
		VertexInfo = VertexData = Items = Faces = FaceDm = Hinges = HingeWeight = State = ClothState = nullptr;
		return;
	}

	FRDGBuilder Graph(RHICmdList);
	{
	RDG_EVENT_SCOPE_STAT(Graph, NeDOCloth, "NeDO cloth");
	if (!Weights) Weights = Graph.ConvertToExternalBuffer(CreateStructuredBuffer(Graph, TEXT("NeDO.Weights"), 4, UE_ARRAY_COUNT(NeDOWeights), NeDOWeights, sizeof(NeDOWeights)));
	if (bLayout || !State) Layout(Graph, Entries);

	// This frame's cloths, animation and bodies.
	TArray<FGPUCloth> Table;
	TArray<FVector4f> Anim, Shapes;
	Anim.SetNumZeroed(NumVertices * 2);
	float DeltaSeconds = 0, Rate = 30;
	uint32 Iterations = 0, Awake = 0, AwakeWork = 0;
	const int32 Override = CVarIterations.GetValueOnRenderThread();
	for (int32 C = 0; C < Entries.Num(); ++C)
	{
		FSlot& S = Slots[C];
		const TOptional<FNeDOFrame>& F = Entries[C].Cloth->Id == S.Id ? Entries[C].Frame : TOptional<FNeDOFrame>();
		FGPUCloth& G = Table.AddZeroed_GetRef();
		G.First = S.First; G.Count = S.Count; G.Valid = S.Valid; G.FirstBlock = S.First / Block; G.Blocks = S.Count / Block;
		G.MaxLog = MaxLog;
		G.InitialLog = FMath::Loge(NeDOInitialScale);
		G.FirstShape = Shapes.Num() / 6;
		if (!F || F->Anim.Num() != int32(S.Valid)) continue;
		const FNeDOMaterial& M = F->Material;
		const bool bReset = S.bNew || F->bReset || S.LastAnim.Num() != F->Anim.Num();
		G.Flags = (F->bActive ? 1u : 0u) | (bReset ? 2u : 0u);
		G.Iterations = Override > 0 ? Override : M.Iterations;
		G.Mu = M.Mu; G.Bulk = M.Bulk; G.Slope = M.Slope; G.Gravity = M.Gravity; G.Thickness = M.Thickness; G.ContactK = M.ContactK;
		G.Friction = M.Friction; G.FrictionEps = M.FrictionEps; G.Drag = M.Drag; G.MaxDistanceK = M.MaxDistanceK; G.Wind = F->Wind;
		const TArray<FVector3f>& From = bReset ? F->Anim : S.LastAnim;
		for (uint32 V = 0; V < S.Valid; ++V)
		{
			Anim[(S.First + V) * 2] = FVector4f(From[V], 1);
			Anim[(S.First + V) * 2 + 1] = FVector4f(F->Anim[V], 1);
		}
		const TArray<FNeDOShape>& Before = !bReset && S.LastShapes.Num() == F->Shapes.Num() ? S.LastShapes : F->Shapes;
		for (int32 I = 0; I < F->Shapes.Num(); ++I)
		{
			Shapes.Add(Before[I].A); Shapes.Add(Before[I].B); Shapes.Add(Before[I].C);
			Shapes.Add(F->Shapes[I].A); Shapes.Add(F->Shapes[I].B); Shapes.Add(F->Shapes[I].C);
		}
		G.Shapes = F->Shapes.Num();
		S.LastAnim = F->Anim;
		S.LastShapes = F->Shapes;
		if (F->bActive)
		{
			S.bNew = false;
			DeltaSeconds = FMath::Max(DeltaSeconds, F->DeltaSeconds);
			Rate = FMath::Max(Rate, M.SubstepRate);
			Iterations = FMath::Max<uint32>(Iterations, G.Iterations);
			Awake += S.Valid;
			AwakeWork += S.Valid * G.Iterations;
		}
	}
	if (Shapes.IsEmpty()) Shapes.SetNumZeroed(6);

	FNeDOParameters Base;
	FMemory::Memzero(Base);
	Base.NumVertices = NumVertices;
	Base.Cloths = Graph.CreateSRV(CreateStructuredBuffer(Graph, TEXT("NeDO.Cloths"), sizeof(FGPUCloth), Table.Num(), Table.GetData(), Table.Num() * sizeof(FGPUCloth)));
	Base.VertexInfo = Graph.CreateSRV(Graph.RegisterExternalBuffer(VertexInfo));
	Base.VertexData = Graph.CreateSRV(Graph.RegisterExternalBuffer(VertexData));
	Base.Items = Graph.CreateSRV(Graph.RegisterExternalBuffer(Items));
	Base.Faces = Graph.CreateSRV(Graph.RegisterExternalBuffer(Faces));
	Base.FaceDm = Graph.CreateSRV(Graph.RegisterExternalBuffer(FaceDm));
	Base.Hinges = Graph.CreateSRV(Graph.RegisterExternalBuffer(Hinges));
	Base.HingeWeight = Graph.CreateSRV(Graph.RegisterExternalBuffer(HingeWeight));
	Base.Anim = Graph.CreateSRV(CreateStructuredBuffer(Graph, TEXT("NeDO.Anim"), 16, Anim.Num(), Anim.GetData(), Anim.Num() * 16));
	Base.Shapes = Graph.CreateSRV(CreateStructuredBuffer(Graph, TEXT("NeDO.Shapes"), 16, Shapes.Num(), Shapes.GetData(), Shapes.Num() * 16));
	Base.Weights = Graph.CreateSRV(Graph.RegisterExternalBuffer(Weights));
	Base.State = Graph.CreateUAV(Graph.RegisterExternalBuffer(State));
	Base.Hidden = Graph.CreateUAV(Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(4, NumVertices * 2 * Width), TEXT("NeDO.Hidden")));
	Base.Pool = Graph.CreateUAV(Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(4, NumBlocks * Width), TEXT("NeDO.Pool")));
	Base.ClothState = Graph.CreateUAV(Graph.RegisterExternalBuffer(ClothState));
	const FRDGBufferRef Output = Graph.CreateBuffer(FRDGBufferDesc::CreateStructuredDesc(16, NumVertices * 2), TEXT("NeDO.Output"));
	Base.Output = Graph.CreateUAV(Output);

	FGlobalShaderMap* const Map = GetGlobalShaderMap(GMaxRHIFeatureLevel);
	const FIntVector PerVertex(FMath::DivideAndRoundUp(NumVertices, 64u), 1, 1), PerBlock(NumBlocks, 1, 1), PerCloth(Slots.Num(), 1, 1);
	auto Pass = [&](auto Shader, const TCHAR* Name, FIntVector Groups, auto&& Edit)
	{
		FNeDOParameters* P = Graph.AllocParameters<FNeDOParameters>();
		*P = Base;
		Edit(*P);
		FComputeShaderUtils::AddPass(Graph, RDG_EVENT_NAME("NeDO %s", Name), Shader, P, Groups);
	};
	auto Nothing = [](FNeDOParameters&) {};

	// A slow frame must not make the next one slower: past 1/30 s the cloth runs behind the clock (as Chaos does past
	// its MaxPhysicsDelta), and no more than two substeps, each at most 1/60 s, where NeDO's network stays stable.
	const float Frame = FMath::Min(DeltaSeconds, 1.f / 30.f);
	const int32 Substeps = Frame > 0 ? FMath::Clamp(FMath::CeilToInt(Frame * Rate - 1e-3f), 1, 2) : 0;
	const float Dt = Substeps ? Frame / Substeps : 0;
	for (int32 Step = 0; Step < Substeps; ++Step)
	{
		auto Substep = [&](FNeDOParameters& P) { P.Dt = Dt; P.Alpha = float(Step + 1) / Substeps; P.AlphaBefore = float(Step) / Substeps; P.FirstSubstep = Step == 0; };
		Pass(TShaderMapRef<FPredictCS>(Map), TEXT("Predict"), PerVertex, Substep);
		for (uint32 It = 0; It < Iterations; ++It)
		{
			auto Iterate = [&](FNeDOParameters& P) { Substep(P); P.Iteration = It; };
			Pass(TShaderMapRef<FGradientCS>(Map), TEXT("Gradient"), PerVertex, Iterate);
			Pass(TShaderMapRef<FStatsCS>(Map), TEXT("Gradient scale"), PerCloth, Iterate);
			Pass(TShaderMapRef<FEncodeCS>(Map), TEXT("Encode"), PerBlock, Iterate);
			Pass(TShaderMapRef<FUpdateCS>(Map), TEXT("Graph block and direction"), PerBlock, Iterate);
			Pass(TShaderMapRef<FFinishCS>(Map), TEXT("Step scale"), PerCloth, Iterate);
			Pass(TShaderMapRef<FApplyCS>(Map), TEXT("Apply"), PerVertex, Iterate);
		}
		Pass(TShaderMapRef<FEndStepCS>(Map), TEXT("End step"), PerVertex, Substep);
	}
	Pass(TShaderMapRef<FOutputCS>(Map), TEXT("Output"), PerVertex, Nothing);

	FReadback* Free = nullptr;
	for (FReadback& R : Ring) if (!R.bBusy) { Free = &R; break; }
	if (Free)
	{
		if (!Free->Buffer) Free->Buffer = MakeUnique<FRHIGPUBufferReadback>(TEXT("NeDO.Readback"));
		Free->Bytes = NumVertices * 2 * 16;
		Free->Frame = FrameNumber;
		Free->Parts.Reset();
		for (int32 C = 0; C < Entries.Num(); ++C)
		{
			const TOptional<FNeDOFrame>& F = Entries[C].Frame;
			if (F && (Table[C].Flags & 1)) Free->Parts.Add({ Entries[C].Cloth, Slots[C].First, Slots[C].Valid, F->Reference });
		}
		AddEnqueueCopyPass(Graph, Free->Buffer.Get(), Output, Free->Bytes);
		Free->bBusy = true;
	}
	if (CVarLog.GetValueOnRenderThread())
		UE_LOG(LogNeDO, Log, TEXT("NeDO: %d cloths, %u vertices, %u awake, %d substeps of %.2f ms, %u iterations (%.1f a vertex)"), Slots.Num(), NumVertices, Awake, Substeps, Dt * 1000, Iterations, Awake ? float(AwakeWork) / Awake : 0.f);
	} // the scope ends before the graph runs
	Graph.Execute();
}

namespace { FNeDOSolver* GSolver = nullptr; }

FNeDOSolver& FNeDOSolver::Get() { check(GSolver); return *GSolver; }

void FNeDOSolver::Startup()
{
	GSolver = new FNeDOSolver();
	GSolver->EndFrameHandle = FCoreDelegates::OnEndFrame.AddRaw(GSolver, &FNeDOSolver::EndFrame);
}

void FNeDOSolver::Shutdown()
{
	if (!GSolver) return;
	FCoreDelegates::OnEndFrame.Remove(GSolver->EndFrameHandle);
	if (GSolver->GPU)
	{
		ENQUEUE_RENDER_COMMAND(NeDOFree)([Gone = MoveTemp(GSolver->GPU)](FRHICommandListImmediate&) mutable { Gone.Reset(); });
	}
	delete GSolver;
	GSolver = nullptr;
}

TSharedRef<FNeDOCloth> FNeDOSolver::Add(TSharedRef<const FNeDOModel> Model, const FVector& Origin)
{
	check(IsInGameThread());
	TSharedRef<FNeDOCloth> Cloth = MakeShared<FNeDOCloth>(Model, Origin);
	Cloths.Add(Cloth);
	return Cloth;
}

void FNeDOSolver::EndFrame()
{
	Cloths.RemoveAll([](const TWeakPtr<FNeDOCloth, ESPMode::ThreadSafe>& C) { return !C.IsValid(); });
	if (Cloths.IsEmpty() && LastLayout.IsEmpty()) return;
	TArray<FNeDOGPU::FEntry> Entries;
	TArray<uint32> Layout;
	for (const TWeakPtr<FNeDOCloth, ESPMode::ThreadSafe>& Weak : Cloths)
	{
		const TSharedPtr<FNeDOCloth, ESPMode::ThreadSafe> Cloth = Weak.Pin();
		if (!Cloth) continue;
		FNeDOGPU::FEntry& E = Entries.AddDefaulted_GetRef();
		E.Cloth = Cloth;
		FScopeLock Scope(&Cloth->Lock);
		E.Frame = MoveTemp(Cloth->Pending);
		Cloth->Pending.Reset();
		Layout.Add(Cloth->Id);
	}
	const bool bLayout = Layout != LastLayout;
	LastLayout = MoveTemp(Layout);
	if (!GPU) GPU = MakeShared<FNeDOGPU, ESPMode::ThreadSafe>();
	ENQUEUE_RENDER_COMMAND(NeDOStep)([GPU = GPU, Entries = MoveTemp(Entries), bLayout, Frame = GFrameCounter](FRHICommandListImmediate& RHICmdList) mutable
	{
		GPU->Run(RHICmdList, MoveTemp(Entries), bLayout, Frame);
	});
}
