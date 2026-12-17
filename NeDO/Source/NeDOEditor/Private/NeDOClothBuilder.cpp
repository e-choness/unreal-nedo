#include "NeDOClothBuilder.h"

#include "Algo/Sort.h"
#include "ChaosCloth/ChaosClothConfig.h"
#include "ClothingAsset.h"
#include "DynamicMesh/DynamicMesh3.h"
#include "DynamicMesh/DynamicMeshAABBTree3.h"
#include "Engine/SkeletalMesh.h"
#include "MeshConstraints.h"
#include "MeshConstraintsUtil.h"
#include "Modules/ModuleManager.h"
#include "NeDOClothConfig.h"
#include "PhysicsEngine/BodySetup.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "PhysicsEngine/SkeletalBodySetup.h"
#include "PointWeightMap.h"
#include "ProjectionTargets.h"
#include "QueueRemesher.h"
#include "Rendering/SkeletalMeshModel.h"

DEFINE_LOG_CATEGORY_STATIC(LogNeDOEditor, Log, All);

using namespace UE::Geometry;

namespace
{
/** The section's triangles with its vertices welded where they coincide (seams of normals and UVs), each layer once. */
bool Weld(const FSkelMeshSection& Section, const FSkeletalMeshLODModel& Lod, TArray<FVector3f>& OutPositions, TArray<uint32>& OutIndices)
{
	TMap<FIntVector, uint32> Seen;
	TArray<uint32> Remap;
	Remap.SetNumUninitialized(Section.SoftVertices.Num());
	for (int32 V = 0; V < Section.SoftVertices.Num(); ++V)
	{
		const FVector3f& P = Section.SoftVertices[V].Position;
		const FIntVector Key(FMath::RoundToInt(P.X * 1000), FMath::RoundToInt(P.Y * 1000), FMath::RoundToInt(P.Z * 1000)); // 10 µm
		if (const uint32* Found = Seen.Find(Key)) { Remap[V] = *Found; continue; }
		Remap[V] = OutPositions.Add(P);
		Seen.Add(Key, Remap[V]);
	}
	// A two-sided face drawn twice (once each way) is one sheet of cloth.
	TSet<FIntVector> Faces;
	for (uint32 T = 0; T < Section.NumTriangles; ++T)
	{
		uint32 C[3];
		for (int32 K = 0; K < 3; ++K) C[K] = Remap[Lod.IndexBuffer[Section.BaseIndex + T * 3 + K] - Section.BaseVertexIndex];
		if (C[0] == C[1] || C[1] == C[2] || C[0] == C[2]) continue;
		if (FVector3f::CrossProduct(OutPositions[C[1]] - OutPositions[C[0]], OutPositions[C[2]] - OutPositions[C[0]]).SizeSquared() < 1e-10f) continue;
		uint32 S[3] = { C[0], C[1], C[2] };
		Algo::Sort(S);
		bool bAgain = false;
		Faces.Add(FIntVector(S[0], S[1], S[2]), &bAgain);
		if (!bAgain) OutIndices.Append({ C[0], C[1], C[2] });
	}
	return !OutIndices.IsEmpty();
}

/** Even triangles of about Length cm, the open edges kept where they are, the surface kept by projection onto the source. */
void Remesh(TArray<FVector3f>& Positions, TArray<uint32>& Indices, float EdgeLength, int32 MaxVertices)
{
	FDynamicMesh3 Mesh;
	for (const FVector3f& P : Positions) Mesh.AppendVertex(FVector3d(P));
	double Area = 0;
	for (int32 T = 0; T < Indices.Num(); T += 3)
	{
		if (Mesh.AppendTriangle(Indices[T], Indices[T + 1], Indices[T + 2]) < 0) continue; // a non-manifold fold: leave it out
		Area += .5 * FVector3d::CrossProduct(FVector3d(Positions[Indices[T + 1]] - Positions[Indices[T]]), FVector3d(Positions[Indices[T + 2]] - Positions[Indices[T]])).Size();
	}
	double Length = EdgeLength;
	if (MaxVertices > 0) Length = FMath::Max(Length, FMath::Sqrt(1.155 * Area / MaxVertices)); // a regular net of edge L holds 1.155 A / L² vertices
	if (Length <= 0) return;

	FDynamicMesh3 Source(Mesh);
	FDynamicMeshAABBTree3 Tree(&Source);
	FMeshProjectionTarget Target(&Source, &Tree);
	FQueueRemesher Remesher(&Mesh);
	FMeshConstraints Constraints;
	FMeshConstraintsUtil::ConstrainAllBoundariesAndSeams(Constraints, Mesh, EEdgeRefineFlags::SplitsOnly, EEdgeRefineFlags::NoConstraint, EEdgeRefineFlags::NoConstraint, true, false);
	Remesher.SetExternalConstraints(MoveTemp(Constraints));
	Remesher.SetProjectionTarget(&Target);
	Remesher.ProjectionMode = FRemesher::ETargetProjectionMode::AfterRefinement;
	Remesher.SetTargetEdgeLength(Length);
	Remesher.bPreventNormalFlips = true;
	Remesher.SmoothSpeedT = .5;
	Remesher.FastestRemesh();
	Mesh.CompactInPlace();

	Positions.Reset(Mesh.VertexCount());
	for (int32 V : Mesh.VertexIndicesItr()) Positions.Add(FVector3f(Mesh.GetVertex(V)));
	Indices.Reset(Mesh.TriangleCount() * 3);
	for (int32 T : Mesh.TriangleIndicesItr())
	{
		const FIndex3i Tri = Mesh.GetTriangle(T);
		Indices.Append({ uint32(Tri.A), uint32(Tri.B), uint32(Tri.C) });
	}
}
}

UClothingAssetCommon* NeDOCloth::Make(USkeletalMesh* Mesh, const FSource& Source, const FString& Name)
{
	FSkeletalMeshModel* const Model = Mesh ? Mesh->GetImportedModel() : nullptr;
	if (!Model || !Model->LODModels.IsValidIndex(Source.LodIndex)) return nullptr;
	const FSkeletalMeshLODModel& Lod = Model->LODModels[Source.LodIndex];
	if (!Lod.Sections.IsValidIndex(Source.SectionIndex) || Lod.Sections[Source.SectionIndex].HasClothingData()) return nullptr;
	const FSkelMeshSection& Section = Lod.Sections[Source.SectionIndex];

	TArray<FVector3f> Positions;
	TArray<uint32> Indices;
	if (!Weld(Section, Lod, Positions, Indices)) return nullptr;
	const int32 Welded = Positions.Num();
	if (Source.EdgeLength > 0 || Source.MaxVertices > 0) Remesh(Positions, Indices, Source.EdgeLength, Source.MaxVertices);
	if (Indices.IsEmpty()) return nullptr;

	// The cloth asset, as the editor's "Create Clothing Data from Section" makes it, from this simulation mesh.
	UClothingAssetCommon* const Asset = NewObject<UClothingAssetCommon>(Mesh, MakeUniqueObjectName(Mesh, UClothingAssetCommon::StaticClass(), FName(*Name)), RF_Transactional);
	Asset->LodData.AddDefaulted();
	FClothLODDataCommon& Data = Asset->LodData[0];
	FClothPhysicalMeshData& Physical = Data.PhysicalMeshData;
	Physical.Reset(Positions.Num(), Indices.Num());
	Physical.Vertices = Positions;
	Physical.Indices = Indices;
	TArray<FVector3f> Normals;
	Normals.SetNumZeroed(Positions.Num());
	for (int32 T = 0; T < Indices.Num(); T += 3)
	{
		const FVector3f N = FVector3f::CrossProduct(Positions[Indices[T + 1]] - Positions[Indices[T]], Positions[Indices[T + 2]] - Positions[Indices[T]]);
		for (int32 K = 0; K < 3; ++K) Normals[Indices[T + K]] += N;
	}
	Asset->UsedBoneNames.AddUnique(Mesh->GetRefSkeleton().GetBoneName(0));
	for (int32 V = 0; V < Positions.Num(); ++V)
	{
		Physical.Normals[V] = Normals[V].GetSafeNormal(UE_SMALL_NUMBER, FVector3f::UpVector);
		Physical.VertexColors[V] = FColor::White;
		FClothVertBoneData& Bones = Physical.BoneData[V];
		Bones.NumInfluences = 1;
		Bones.BoneIndices[0] = 0;
		Bones.BoneWeights[0] = 1;
	}
	Physical.MaxBoneWeights = 1;

	// Max Distance, on the simulation mesh and as the LOD's paintable mask (which the Cloth Paint tool edits).
	FPointWeightMap& Distances = Physical.AddWeightMap(EWeightMapTargetCommon::MaxDistance);
	Distances.Initialize(Positions.Num());
	for (int32 V = 0; V < Positions.Num(); ++V) Distances.Values[V] = Source.MaxDistanceAt ? FMath::Max(0.f, Source.MaxDistanceAt(Positions[V])) : 0.f;
	Data.PointWeightMaps.AddDefaulted();
	Data.PointWeightMaps.Last().Initialize(Distances, EWeightMapTargetCommon::MaxDistance);
	Data.PointWeightMaps.Last().bEnabled = true;

	// Its own guid, which the bound section refers to (protected, and a property: set as the factory does, by reflection).
	if (FStructProperty* Guid = FindFProperty<FStructProperty>(UClothingAssetBase::StaticClass(), TEXT("AssetGuid")))
		*Guid->ContainerPtrToValuePtr<FGuid>(Asset) = FGuid::NewGuid();
	Asset->PhysicsAsset = Source.Bodies;
	for (UClass* Class : { UNeDOClothConfig::StaticClass(), UChaosClothConfig::StaticClass() })
		Asset->ClothConfigs.Add(Class->GetFName(), NewObject<UClothConfigBase>(Asset, Class, Class->GetFName(), RF_Transactional));
	Asset->RefreshBoneMapping(Mesh);
	Asset->CalculateReferenceBoneIndex();
	Asset->InvalidateFlaggedCachedData(EClothingCachedDataFlagsCommon::All);

	Mesh->AddClothingAsset(Asset);
	if (!Asset->BindToSkeletalMesh(Mesh, Source.LodIndex, Source.SectionIndex, 0))
	{
		UE_LOG(LogNeDOEditor, Warning, TEXT("%s: the cloth %s did not bind to section %d"), *Mesh->GetName(), *Name, Source.SectionIndex);
		return nullptr;
	}
	UE_LOG(LogNeDOEditor, Display, TEXT("%s: cloth %s, %d vertices simulated (%d drawn), %d triangles"), *Mesh->GetName(), *Name, Positions.Num(), Welded, Indices.Num() / 3);
	return Asset;
}

UPhysicsAsset* NeDOCloth::MakeBodies(USkeletalMesh* Mesh, const FKAggregateGeom& Shapes)
{
	const FName Name(*(Mesh->GetName() + TEXT("_Bodies")));
	UPhysicsAsset* Bodies = FindObject<UPhysicsAsset>(Mesh->GetPackage(), *Name.ToString());
	if (!Bodies) Bodies = NewObject<UPhysicsAsset>(Mesh->GetPackage(), Name, RF_Public | RF_Standalone);
	Bodies->SkeletalBodySetups.Reset();
	USkeletalBodySetup* const Body = NewObject<USkeletalBodySetup>(Bodies, NAME_None, RF_Transactional);
	Body->BoneName = Mesh->GetRefSkeleton().GetBoneName(0);
	Body->AggGeom = Shapes;
	Body->PhysicsType = PhysType_Kinematic;
	Bodies->SkeletalBodySetups.Add(Body);
	Bodies->UpdateBodySetupIndexMap();
	Bodies->UpdateBoundsBodiesArray();
	Bodies->SetPreviewMesh(Mesh);
	return Bodies;
}

IMPLEMENT_MODULE(FDefaultModuleImpl, NeDOEditor)
