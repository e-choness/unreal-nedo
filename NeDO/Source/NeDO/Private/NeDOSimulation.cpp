#include "NeDOSimulation.h"

#include "Camera/PlayerCameraManager.h"
#include "ChaosCloth/ChaosClothConfig.h"
#include "ClothingAsset.h"
#include "Components/SkeletalMeshComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/World.h"
#include "GameFramework/PlayerController.h"
#include "NeDOClothConfig.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "PhysicsEngine/SkeletalBodySetup.h"
#include "SceneInterface.h"
#include "Utils/ClothingMeshUtils.h"

namespace
{
constexpr float MaxPhysicsDelta = 1.f / 20.f;
TAutoConsoleVariable<float> CVarWindScale(TEXT("nedo.WindScale"), 1.f, TEXT("NeDO: scales the wind on every cloth, on top of each cloth's WindScale."));
TAutoConsoleVariable<int32> CVarAwake(TEXT("nedo.Awake"), 0, TEXT("NeDO: 1 simulates every cloth, seen or not and however far (for measuring)."));
}

int32 FNeDOSimulation::GetNumIterations() const
{
	int32 Most = 0;
	for (const FActor& A : Actors) Most = FMath::Max(Most, A.Material.Iterations);
	return Most;
}

void FNeDOSimulation::CreateActor(USkeletalMeshComponent* InOwnerComponent, const UClothingAssetBase* InAsset, int32 SimDataIndex)
{
	const UClothingAssetCommon* const Asset = Cast<UClothingAssetCommon>(InAsset);
	const UNeDOClothConfig* const Config = Asset ? Asset->GetClothConfig<UNeDOClothConfig>() : nullptr;
	if (!Config || Asset->LodData.IsEmpty())
	{
		UE_LOG(LogNeDO, Warning, TEXT("NeDO: %s has no NeDO config; not simulated"), *GetNameSafe(InAsset));
		return;
	}

	FActor& A = Actors.AddDefaulted_GetRef();
	A.SimDataIndex = SimDataIndex;
	A.Mesh = Asset->LodData[0].PhysicalMeshData;
	A.BoneMap = Asset->UsedBoneIndices;
	A.ReferenceBone = Asset->ReferenceBoneIndex;
	A.MeshLod = FMath::Max(0, Asset->LodMap.IndexOfByKey(0));
	A.SleepDistance = Config->SleepDistance;
	A.DetailDistance = Config->DetailDistance;

	float Density = Config->Density, GravityScale = Config->GravityScale;
	A.Material = FNeDOMaterial::From(*Config, GravityScale);
	if (const UChaosClothConfig* const Chaos = Config->bUseChaosConfig ? Asset->GetClothConfig<UChaosClothConfig>() : nullptr)
	{
		// Chaos' own units for these match NeDO's: kg/m², a friction coefficient, cm; its stiffnesses do not.
		Density = Chaos->Density;
		GravityScale = Chaos->GravityScale;
		A.Material.Friction = Chaos->FrictionCoefficient;
		A.Material.Thickness = Chaos->CollisionThickness * .01f;
	}
	A.GravityScale = GravityScale;
	A.WindScale = Config->WindScale;
	if (const FPointWeightMap* const Distances = A.Mesh.FindWeightMap(EWeightMapTargetCommon::MaxDistance))
		for (float D : Distances->Values) A.MaxDistance = FMath::Max(A.MaxDistance, D);

	// The solver works around the cloth's own middle where it was made: a cloth whose points lie far from its bone
	// (a prop baked in world space, its component at the world's origin) would otherwise be solved hundreds of metres
	// out, where a float keeps only tens of microns, and a hem's millimetre edges shake with the rounding.
	const TArray<FTransform>& Bones = InOwnerComponent->GetComponentSpaceTransforms();
	const FTransform Reference = Bones.IsValidIndex(A.ReferenceBone) ? Bones[A.ReferenceBone] * InOwnerComponent->GetComponentTransform() : InOwnerComponent->GetComponentTransform();
	FBox3f Extent(ForceInit);
	for (const FVector3f& P : A.Mesh.Vertices) Extent += P;
	const FVector3f Centre = Extent.IsValid ? Extent.GetCenter() : FVector3f::ZeroVector;
	A.Cloth = FNeDOSolver::Get().Add(FNeDOModel::Build(A.Mesh, Centre, Density, Config->BendingStiffness, Config->PinDistance), Reference.TransformPosition(FVector(Centre)));

	// The physics asset's bodies, as Chaos takes them: spheres, capsules, tapered capsules (as capsules) and boxes.
	const USkeletalMesh* const Mesh = InOwnerComponent->GetSkeletalMeshAsset();
	if (Asset->PhysicsAsset && Mesh)
	{
		for (const USkeletalBodySetup* Body : Asset->PhysicsAsset->SkeletalBodySetups)
		{
			const int32 Bone = Body ? Mesh->GetRefSkeleton().FindBoneIndex(Body->BoneName) : INDEX_NONE;
			if (Bone == INDEX_NONE) continue;
			for (const FKSphereElem& S : Body->AggGeom.SphereElems)
				A.Colliders.Add({ Bone, FNeDOShape::Sphere, FTransform(S.Center), S.Radius });
			for (const FKSphylElem& S : Body->AggGeom.SphylElems)
				A.Colliders.Add({ Bone, FNeDOShape::Capsule, FTransform(S.Rotation, S.Center), S.Radius, S.Length });
			for (const FKTaperedCapsuleElem& S : Body->AggGeom.TaperedCapsuleElems)
				A.Colliders.Add({ Bone, FNeDOShape::Capsule, FTransform(S.Rotation, S.Center), FMath::Max(S.Radius0, S.Radius1), S.Length });
			for (const FKBoxElem& S : Body->AggGeom.BoxElems)
				A.Colliders.Add({ Bone, FNeDOShape::Box, FTransform(S.Rotation, S.Center), 0, 0, FVector(S.X, S.Y, S.Z) * .5 });
		}
	}
}

void FNeDOSimulation::FillContextAndPrepareTick(const USkeletalMeshComponent* InComponent, float InDeltaTime, IClothingSimulationContext* InOutContext, bool bIsInitialization, bool bForceTeleportResetOnly)
{
	FNeDOContext* const Context = static_cast<FNeDOContext*>(InOutContext);
	Context->Fill(InComponent, InDeltaTime, MaxPhysicsDelta, bIsInitialization);
	Context->ViewDistance = 0;
	if (const UWorld* const World = InComponent->GetWorld(); World && !World->ViewLocationsRenderedLastFrame.IsEmpty())
	{
		Context->ViewDistance = TNumericLimits<float>::Max();
		const FVector Here = InComponent->Bounds.Origin;
		for (const FVector& View : World->ViewLocationsRenderedLastFrame)
			Context->ViewDistance = FMath::Min<float>(Context->ViewDistance, FMath::Max(0., FVector::Dist(View, Here) - InComponent->Bounds.SphereRadius));
	}
	Context->bSeen = IsSeen(InComponent);
	Gust(InComponent, *Context);
	Context->External = External;
	if (bForceTeleportResetOnly) ForceClothNextUpdateTeleportAndReset_AnyThread();
}

void FNeDOSimulation::Gust(const USkeletalMeshComponent* InComponent, FNeDOContext& Context)
{
	// The engine hands cloth a wind source's steady speed only; its gust amounts are left to foliage. Here they swell the
	// wind as slow noise that travels downwind, so panels along the wind's way take a gust one after another.
	const UWorld* const World = InComponent->GetWorld();
	if (!World || !World->Scene || Context.WindVelocity.IsNearlyZero()) return;
	FVector Direction;
	float Speed, MinGust, MaxGust;
	World->Scene->GetWindParameters_GameThread(InComponent->Bounds.Origin, Direction, Speed, MinGust, MaxGust);
	if (MaxGust <= 0 || Speed <= 0) return;
	const double Delay = InComponent->Bounds.Origin.Dot(Direction) * .01 / Speed; // seconds for the air to get here
	const double T = World->GetTimeSeconds() - Delay;
	const float Swell = FMath::Clamp(.5f + .35f * FMath::PerlinNoise1D(float(T * .23)) + .25f * FMath::PerlinNoise1D(float(T * .91 + 17.)), 0.f, 1.f);
	Context.WindVelocity *= 1. + FMath::Lerp(MinGust, MaxGust, Swell);
}

bool FNeDOSimulation::IsSeen(const USkeletalMeshComponent* InComponent)
{
	// Ray tracing marks every moving mesh near a view as rendered on screen (r.RayTracing.DynamicGeometryLastRenderTimeUpdateDistance),
	// and shadows mark it rendered too, so WasRecentlyRendered says little here. A cloth is seen when its bounds cross a
	// player's view cone, or was in the last half second, so a glance away does not stop it mid-swing.
	const UWorld* const World = InComponent->GetWorld();
	if (!World) return true;
	const double Now = World->GetTimeSeconds();
	bool bAnyCamera = false;
	for (FConstPlayerControllerIterator It = World->GetPlayerControllerIterator(); It; ++It)
	{
		const APlayerController* const Player = It->Get();
		const APlayerCameraManager* const Camera = Player ? Player->PlayerCameraManager.Get() : nullptr;
		if (!Camera || !Player->IsLocalController()) continue;
		bAnyCamera = true;
		const FMinimalViewInfo& View = Camera->GetCameraCacheView();
		const FVector Offset = InComponent->Bounds.Origin - View.Location;
		const double Distance = Offset.Size(), Radius = InComponent->Bounds.SphereRadius;
		const double Aspect = View.AspectRatio > 0 ? View.AspectRatio : 16. / 9.;
		const double Half = FMath::Atan(FMath::Tan(FMath::DegreesToRadians(View.FOV * .5)) * FMath::Sqrt(1 + 1 / (Aspect * Aspect)));
		if (Distance <= Radius
			|| FMath::Acos(FMath::Clamp(Offset.Dot(View.Rotation.Vector()) / Distance, -1., 1.)) <= Half + FMath::Asin(FMath::Min(1., Radius / Distance)))
		{
			LastSeen = Now;
			return true;
		}
	}
	if (!bAnyCamera) return InComponent->WasRecentlyRendered(.5f);
	return Now - LastSeen < .5;
}

bool FNeDOSimulation::ShouldSimulateLOD(int32 OwnerLODIndex) const
{
	for (const FActor& A : Actors) if (A.MeshLod == OwnerLODIndex) return true;
	return false;
}

void FNeDOSimulation::AddExternalCollisions(const FClothCollisionData& InData)
{
	// Spheres joined in pairs are capsules (a limb of a character lent by AddClothCollisionSource); the rest are spheres.
	// Each is kept in component space: A = centre (or one end) and radius, B = the other end and the kind.
	TBitArray<> Joined(false, InData.Spheres.Num());
	for (const FClothCollisionPrim_SphereConnection& Pair : InData.SphereConnections)
	{
		if (!InData.Spheres.IsValidIndex(Pair.SphereIndices[0]) || !InData.Spheres.IsValidIndex(Pair.SphereIndices[1])) continue;
		const FClothCollisionPrim_Sphere &P = InData.Spheres[Pair.SphereIndices[0]], &Q = InData.Spheres[Pair.SphereIndices[1]];
		FNeDOShape& S = External.AddDefaulted_GetRef();
		S.A = FVector4f(FVector3f(P.LocalPosition), FMath::Max(P.Radius, Q.Radius));
		S.B = FVector4f(FVector3f(Q.LocalPosition), float(FNeDOShape::Capsule));
		Joined[Pair.SphereIndices[0]] = true;
		Joined[Pair.SphereIndices[1]] = true;
	}
	for (int32 I = 0; I < InData.Spheres.Num(); ++I)
	{
		if (Joined[I]) continue;
		FNeDOShape& S = External.AddDefaulted_GetRef();
		S.A = FVector4f(FVector3f(InData.Spheres[I].LocalPosition), InData.Spheres[I].Radius);
		S.B = FVector4f(FVector3f(InData.Spheres[I].LocalPosition), float(FNeDOShape::Sphere));
	}
}

void FNeDOSimulation::ForceClothNextUpdateTeleportAndReset_AnyThread()
{
	for (FActor& A : Actors) A.bReset = true;
}

void FNeDOSimulation::Simulate_AnyThread(const IClothingSimulationContext* InContext)
{
	const FNeDOContext* const C = static_cast<const FNeDOContext*>(InContext);
	const FTransform& ToWorld = C->ComponentToWorld;
	const bool bTeleport = C->TeleportMode != EClothingTeleportMode::None;
	for (FActor& A : Actors)
	{
		if (!A.Cloth) continue;
		// Skinned in component space (SkinPhysicsMesh expresses its result in the space it is given, the inverse of a
		// transform applied), then taken to the world in double: a prop far from the origin keeps its millimetres.
		TArray<FVector3f> Local, Normals;
		ClothingMeshUtils::SkinPhysicsMesh(A.BoneMap, A.Mesh, FTransform::Identity, C->RefToLocals.GetData(), C->RefToLocals.Num(), Local, Normals);
		FTransform Placed = ToWorld;
		Placed.SetScale3D(FVector::OneVector); // the skinning matrices carry the component's scale
		TArray<FVector> World;
		World.SetNumUninitialized(Local.Num());
		for (int32 I = 0; I < Local.Num(); ++I) { World[I] = Placed.TransformPosition(FVector(Local[I])); Normals[I] = FVector3f(Placed.TransformVectorNoScale(FVector(Normals[I]))); }
		FTransform Reference = C->BoneTransforms.IsValidIndex(A.ReferenceBone) ? C->BoneTransforms[A.ReferenceBone] * ToWorld : ToWorld;
		Reference.SetScale3D(FVector::OneVector);

		FNeDOFrame Frame;
		Frame.Anim.SetNumUninitialized(World.Num());
		A.AnimLocal.SetNumUninitialized(World.Num());
		A.AnimNormals.SetNumUninitialized(World.Num());
		A.Bounds = FBox(ForceInit);
		const FVector& Origin = A.Cloth->Origin;
		for (int32 I = 0; I < World.Num(); ++I)
		{
			const FVector& P = World[I];
			Frame.Anim[I] = NeDOSpace::ToSim(P, Origin);
			A.AnimLocal[I] = FVector3f(Reference.InverseTransformPosition(P));
			A.AnimNormals[I] = FVector3f(Reference.InverseTransformVectorNoScale(FVector(Normals[I])));
			A.Bounds += ToWorld.InverseTransformPosition(P);
		}
		A.Bounds = A.Bounds.ExpandBy(A.MaxDistance + 10.);

		// The bodies at the frame's end, in NeDO's frame. A box's axes are reordered so they stay right-handed.
		for (const FCollider& K : A.Colliders)
		{
			if (!C->BoneTransforms.IsValidIndex(K.Bone)) continue;
			const FTransform Pose = K.Local * C->BoneTransforms[K.Bone] * ToWorld;
			const float Scale = Pose.GetMaximumAxisScale();
			FNeDOShape& S = Frame.Shapes.AddDefaulted_GetRef();
			if (K.Kind == FNeDOShape::Box)
			{
				const FVector Ax = Pose.GetUnitAxis(EAxis::X), Ay = Pose.GetUnitAxis(EAxis::Y), Az = Pose.GetUnitAxis(EAxis::Z);
				const FVector Sx(Ax.X, Ax.Z, Ax.Y), Sy(Az.X, Az.Z, Az.Y), Sz(Ay.X, Ay.Z, Ay.Y);
				const FQuat4f Q(FQuat(FMatrix(Sx, Sy, Sz, FVector::ZeroVector)));
				const FVector Half = K.Half * Pose.GetScale3D();
				S.A = FVector4f(NeDOSpace::ToSim(Pose.GetLocation(), Origin), 0);
				S.B = FVector4f(FVector3f(Half.X, Half.Z, Half.Y) * .01f, float(FNeDOShape::Box));
				S.C = FVector4f(Q.X, Q.Y, Q.Z, Q.W);
			}
			else if (K.Kind == FNeDOShape::Capsule)
			{
				const FVector Half = Pose.GetUnitAxis(EAxis::Z) * (K.Length * .5 * Scale);
				S.A = FVector4f(NeDOSpace::ToSim(Pose.GetLocation() - Half, Origin), K.Radius * Scale * .01f);
				S.B = FVector4f(NeDOSpace::ToSim(Pose.GetLocation() + Half, Origin), float(FNeDOShape::Capsule));
			}
			else
			{
				S.A = FVector4f(NeDOSpace::ToSim(Pose.GetLocation(), Origin), K.Radius * Scale * .01f);
				S.B = FVector4f(S.A.X, S.A.Y, S.A.Z, float(FNeDOShape::Sphere));
			}
		}

		// Lent bodies, from component space.
		for (const FNeDOShape& K : C->External)
		{
			FNeDOShape& S = Frame.Shapes.AddDefaulted_GetRef();
			const float Radius = K.A.W * float(ToWorld.GetMaximumAxisScale()) * .01f;
			S.A = FVector4f(NeDOSpace::ToSim(ToWorld.TransformPosition(FVector(FVector3f(K.A))), Origin), Radius);
			S.B = FVector4f(NeDOSpace::ToSim(ToWorld.TransformPosition(FVector(FVector3f(K.B))), Origin), K.B.W);
		}

		Frame.Material = A.Material;
		if (A.DetailDistance > 0 && C->ViewDistance > A.DetailDistance) Frame.Material.Iterations = FMath::Max(3, A.Material.Iterations / 2);
		Frame.Material.Gravity = float(C->WorldGravity.Size()) * .01f * A.GravityScale;
		Frame.Wind = NeDOSpace::ToSimVector(C->WindVelocity) * (100.f * A.WindScale * CVarWindScale.GetValueOnAnyThread()); // m/s, as Chaos reads a wind source's speed
		Frame.Reference = Reference;
		Frame.DeltaSeconds = C->DeltaSeconds;
		Frame.bReset = A.bReset || bTeleport;
		Frame.bActive = CVarAwake.GetValueOnAnyThread() || (C->bSeen && (A.SleepDistance <= 0 || C->ViewDistance <= A.SleepDistance));
		A.bReset = false;
		A.Cloth->Submit(MoveTemp(Frame));
	}
}

namespace
{
TAutoConsoleVariable<int32> CVarStats(TEXT("nedo.Stats"), 0, TEXT("NeDO: every half second, log how far each simulated cloth hangs from its rest pose (cm), the farthest point and the mean."));
}

void FNeDOSimulation::AppendSimulationData(TMap<int32, FClothSimulData>& InOutData, const USkeletalMeshComponent* OwnerComponent, const USkinnedMeshComponent* OverrideComponent) const
{
	const FTransform& Owner = OwnerComponent->GetComponentTransform();
	const TArray<FTransform>& Bones = OverrideComponent ? OverrideComponent->GetComponentSpaceTransforms() : OwnerComponent->GetComponentSpaceTransforms();
	for (const FActor& A : Actors)
	{
		if (!A.Cloth || A.AnimLocal.IsEmpty())
		{
			InOutData.Remove(A.SimDataIndex);
			continue;
		}
		const int32 Bone = OverrideComponent ? OwnerComponent->GetLeaderBoneMap()[A.ReferenceBone] : A.ReferenceBone;
		FTransform Reference = Bones.IsValidIndex(Bone) ? Bones[Bone] * Owner : Owner;
		Reference.SetScale3D(FVector::OneVector);

		FClothSimulData& Data = InOutData.FindOrAdd(A.SimDataIndex);
		Data.Transform = Reference;
		Data.ComponentRelativeTransform = Reference.GetRelativeTransform(Owner);
		Data.LODIndex = A.MeshLod;

		FNeDOResult Result;
		if (A.Cloth->Latest(Result) && Result.Positions.Num() == A.AnimLocal.Num())
		{
			// Relative to the reference bone as it was when this result was stepped.
			Data.Positions.SetNumUninitialized(Result.Positions.Num());
			Data.Normals.SetNumUninitialized(Result.Positions.Num());
			for (int32 I = 0; I < Result.Positions.Num(); ++I)
			{
				Data.Positions[I] = FVector3f(Result.Reference.InverseTransformPosition(NeDOSpace::FromSim(Result.Positions[I], A.Cloth->Origin)));
				Data.Normals[I] = FVector3f(Result.Reference.InverseTransformVectorNoScale(NeDOSpace::FromSimVector(Result.Normals[I])));
			}
			if (CVarStats.GetValueOnGameThread() && GFrameCounter % 30 == 0)
			{
				float Far = 0, Sum = 0, Facing = 0;
				for (int32 I = 0; I < A.AnimLocal.Num(); ++I)
				{
					const float D = FVector3f::Dist(Data.Positions[I], A.AnimLocal[I]);
					Far = FMath::Max(Far, D);
					Sum += D;
					Facing += Data.Normals[I] | A.AnimNormals[I];
				}
				UE_LOG(LogTemp, Display, TEXT("NeDO stats: %s %.2f cm farthest, %.2f mean, normals %.2f"), *GetNameSafe(OwnerComponent->GetSkeletalMeshAsset()), Far, Sum / A.AnimLocal.Num(), Facing / A.AnimLocal.Num());
			}
		}
		else
		{
			Data.Positions = TArray<FVector3f, TAlignedHeapAllocator<16>>(A.AnimLocal);
			Data.Normals = TArray<FVector3f, TAlignedHeapAllocator<16>>(A.AnimNormals);
		}
	}
}

FBoxSphereBounds FNeDOSimulation::GetBounds(const USkeletalMeshComponent* InOwnerComponent) const
{
	FBox Box(ForceInit);
	for (const FActor& A : Actors) if (A.Bounds.IsValid) Box += A.Bounds;
	return Box.IsValid ? FBoxSphereBounds(Box) : FBoxSphereBounds(ForceInit);
}
