#pragma once

#include "ClothPhysicalMeshData.h"
#include "ClothingSimulation.h"
#include "NeDOSolver.h"

class UClothingAssetCommon;

/** What the engine gathers for a cloth each frame (bones, wind, gravity, teleports), and how far the nearest view is. */
class FNeDOContext final : public FClothingSimulationContextCommon
{
public:
	float ViewDistance = 0;
	/** In a player's view, or was a moment ago: cloth nobody sees rests. */
	bool bSeen = true;
	/** Bodies lent by other components (AddClothCollisionSource) or found around it, in component space. */
	TArray<FNeDOShape> External;
};

/**
 * The NeDO cloths of one skeletal mesh component. The engine drives it like any clothing simulation: it skins the
 * simulation mesh and poses the colliders here, hands that to the solver, and shows the newest positions the GPU has
 * sent back, relative to the reference bone (so the cloth stays on the body while its answer is a frame or two old).
 */
class FNeDOSimulation final : public IClothingSimulationInterface
{
public:
	virtual ~FNeDOSimulation() override = default;

	virtual int32 GetNumCloths() const override { return Actors.Num(); }
	virtual int32 GetNumIterations() const override;

protected:
	virtual void CreateActor(USkeletalMeshComponent* InOwnerComponent, const UClothingAssetBase* InAsset, int32 SimDataIndex) override;
	virtual void EndCreateActor() override {}
	virtual IClothingSimulationContext* CreateContext() override { return new FNeDOContext(); }
	virtual void FillContextAndPrepareTick(const USkeletalMeshComponent* InComponent, float InDeltaTime, IClothingSimulationContext* InOutContext, bool bIsInitialization, bool bForceTeleportResetOnly) override;
	virtual void Initialize() override {}
	virtual void Shutdown() override { Actors.Reset(); }
	/** Swells the context's wind by the wind sources' gusts. */
	static void Gust(const USkeletalMeshComponent* InComponent, FNeDOContext& Context);
	/** Whether a player looks towards the cloth, or did a moment ago. */
	bool IsSeen(const USkeletalMeshComponent* InComponent);
	double LastSeen = -1e9;

	virtual bool ShouldSimulateLOD(int32 OwnerLODIndex) const override;
	virtual void Simulate_AnyThread(const IClothingSimulationContext* InContext) override;
	virtual void ForceClothNextUpdateTeleportAndReset_AnyThread() override;
	virtual void HardResetSimulation(const IClothingSimulationContext* InContext) override { ForceClothNextUpdateTeleportAndReset_AnyThread(); }
	virtual void DestroyActors() override { Actors.Reset(); }
	virtual void DestroyContext(IClothingSimulationContext* InContext) override { delete static_cast<FNeDOContext*>(InContext); }
	virtual void AppendSimulationData(TMap<int32, FClothSimulData>& InOutData, const USkeletalMeshComponent* OwnerComponent, const USkinnedMeshComponent* OverrideComponent) const override;
	virtual FBoxSphereBounds GetBounds(const USkeletalMeshComponent* InOwnerComponent) const override;
	virtual void AddExternalCollisions(const FClothCollisionData& InData) override;
	virtual void ClearExternalCollisions() override { External.Reset(); }

private:
	/** A body of the physics asset the cloth collides with, on its bone. */
	struct FCollider
	{
		int32 Bone = INDEX_NONE;
		FNeDOShape::EKind Kind = FNeDOShape::Sphere;
		FTransform Local;
		float Radius = 0, Length = 0;
		FVector Half = FVector::ZeroVector;
	};

	struct FActor
	{
		int32 SimDataIndex = INDEX_NONE;
		int32 MeshLod = 0;
		TSharedPtr<FNeDOCloth, ESPMode::ThreadSafe> Cloth;
		FClothPhysicalMeshData Mesh;
		TArray<int32> BoneMap;
		int32 ReferenceBone = 0;
		FNeDOMaterial Material;
		float GravityScale = 1;
		float WindScale = 1;
		float SleepDistance = 0;
		float DetailDistance = 0;
		float MaxDistance = 0;
		TArray<FCollider> Colliders;
		bool bReset = true;
		// The animated pose relative to the reference bone: shown until the GPU has answered.
		TArray<FVector3f> AnimLocal, AnimNormals;
		FBox Bounds = FBox(ForceInit); // component space
	};

	TArray<FActor> Actors;
	/** External bodies in component space, as spheres and capsules (A, B, radius) with the kind in B.w. */
	TArray<FNeDOShape> External;
};
