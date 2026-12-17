#pragma once

#include "CoreMinimal.h"

struct FClothPhysicalMeshData;
class UNeDOClothConfig;

DECLARE_LOG_CATEGORY_EXTERN(LogNeDO, Log, All);

/**
 * NeDO works in its own frame: metres, y up. Unreal's (X, Y, Z) centimetres become (X, Z, Y) / 100 around an origin
 * near the cloth, so that the GPU's floats stay small. The swap is a reflection, which the energies do not mind.
 */
namespace NeDOSpace
{
inline FVector3f ToSim(const FVector& World, const FVector& Origin) { const FVector D = (World - Origin) * .01; return FVector3f(D.X, D.Z, D.Y); }
inline FVector3f ToSimVector(const FVector& V) { return FVector3f(V.X, V.Z, V.Y) * .01f; }
inline FVector FromSim(const FVector3f& S, const FVector& Origin) { return Origin + FVector(S.X, S.Z, S.Y) * 100.; }
inline FVector FromSimVector(const FVector3f& S) { return FVector(S.X, S.Z, S.Y); }
}

/** What the cloth is made of, in NeDO's units (see nedo/config.py). */
struct FNeDOMaterial
{
	float Mu = 10.f;            // tri_ke, N/m
	float Bulk = 30.f;          // tri_ka + tri_ke
	float Slope = 0.f;          // the stretching energy's linear extension below J = 1e-10
	float Gravity = 9.81f;
	float Thickness = .01f;     // body contact radius, m
	float ContactK = 1000.f;
	float Friction = .6f;
	float FrictionEps = .01f;
	float Drag = 1.f;
	float MaxDistanceK = 1.f;
	int32 Iterations = 10;
	float SubstepRate = 120.f;

	static FNeDOMaterial From(const UNeDOClothConfig& Config, float GravityScale);
};

/** A cloth's rest geometry and topology, built once from the clothing asset's simulation mesh. */
struct FNeDOModel
{
	int32 Vertices = 0;
	TArray<float> Mass;                 // kg
	TArray<float> MaxDistance;          // m: how far the vertex may stray from its animated position
	TArray<bool> Pinned;                // follows the animation exactly
	TArray<FUintVector4> Faces;         // i, j, k, area (float bits)
	TArray<FVector4f> FaceDm;           // inverse of the rest shape: 00, 10, 01, 11
	TArray<FUintVector4> Hinges;        // opposite corners, then the shared edge
	TArray<FVector2f> HingeWeight;      // edge_ke * rest length, and the angle the hinge rests at
	TArray<uint32> FaceStart, FaceItems, HingeStart, HingeItems, GraphStart, GraphItems;

	/** Builds the model in NeDO's frame; Density in kg/m², BendingStiffness as edge_ke. */
	/** Centre: a point near the cloth in the mesh's space, which the rest shape is measured from (float precision). */
	static TSharedRef<FNeDOModel> Build(const FClothPhysicalMeshData& Mesh, const FVector3f& Centre, float Density, float BendingStiffness, float PinDistance);
};

/** A shape the cloth rests on: a sphere, a capsule or a box, in NeDO's frame. */
struct FNeDOShape
{
	enum EKind : uint8 { Sphere, Capsule, Box };
	FVector4f A = FVector4f::Zero();   // centre or first end, radius
	FVector4f B = FVector4f::Zero();   // second end or half extents, kind
	FVector4f C = FVector4f(0, 0, 0, 1); // rotation
};

/** One frame of input for a cloth. */
struct FNeDOFrame
{
	TArray<FVector3f> Anim;             // animated positions at the frame's end
	TArray<FNeDOShape> Shapes;
	FVector3f Wind = FVector3f::ZeroVector;
	FNeDOMaterial Material;
	FTransform Reference;               // the cloth's reference bone in the world, which the result is given relative to
	float DeltaSeconds = 0;
	bool bReset = false;
	bool bActive = true;
};

struct FNeDOResult
{
	TArray<FVector3f> Positions, Normals; // NeDO's frame
	FTransform Reference;
	uint64 Frame = 0;
};

/** The game thread's handle on a cloth in the solver. Thread safe. */
class FNeDOCloth : public TSharedFromThis<FNeDOCloth, ESPMode::ThreadSafe>
{
public:
	FNeDOCloth(TSharedRef<const FNeDOModel> InModel, const FVector& InOrigin);

	/** Hands the solver this frame's input. */
	void Submit(FNeDOFrame&& Frame);
	/** The newest result the GPU has sent back, if any. */
	bool Latest(FNeDOResult& Out) const;

	const TSharedRef<const FNeDOModel> Model;
	const FVector Origin;
	const uint32 Id;

private:
	friend class FNeDOSolver;
	friend class FNeDOGPU;
	mutable FCriticalSection Lock;
	TOptional<FNeDOFrame> Pending;
	FNeDOResult Result;
	bool bHasResult = false;
};

/** Steps every NeDO cloth of the frame together on the GPU, once a frame. */
class FNeDOSolver
{
public:
	static FNeDOSolver& Get();
	static void Startup();
	static void Shutdown();

	TSharedRef<FNeDOCloth> Add(TSharedRef<const FNeDOModel> Model, const FVector& Origin);
	/** GPU time of the last measured frame, for "nedo.Stats". */
	int32 NumCloths() const { return Cloths.Num(); }

private:
	void EndFrame();
	TArray<TWeakPtr<FNeDOCloth, ESPMode::ThreadSafe>> Cloths;
	TArray<uint32> LastLayout;
	TSharedPtr<class FNeDOGPU, ESPMode::ThreadSafe> GPU;
	FDelegateHandle EndFrameHandle;
};
