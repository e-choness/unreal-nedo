#include "NeDOClothBuilder.h"

#include "Algo/Sort.h"
#include "ChaosCloth/ChaosClothConfig.h"
#include "ClothingAsset.h"
#include "DynamicMesh/DynamicMesh3.h"
#include "Engine/SkeletalMesh.h"
#include "MeshConstraints.h"
#include "MeshConstraintsUtil.h"
#include "MeshSimplification.h"
#include "Modules/ModuleManager.h"
#include "NeDOClothConfig.h"
#include "PhysicsEngine/BodySetup.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "PhysicsEngine/SkeletalBodySetup.h"
#include "PointWeightMap.h"
#include "Rendering/SkeletalMeshModel.h"
#include "SkeletalMeshClothingSystemUtilities.h"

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

/** At most MaxVertices points, the panel's outline kept: fewer points for the solver where the drawn mesh has more than it needs. */
void Simplify(TArray<FVector3f>& Positions, TArray<uint32>& Indices, int32 MaxVertices)
{
	if (MaxVertices <= 0 || Positions.Num() <= MaxVertices) return;
	FDynamicMesh3 Mesh;
	for (const FVector3f& P : Positions) Mesh.AppendVertex(FVector3d(P));
	for (int32 T = 0; T < Indices.Num(); T += 3)
		Mesh.AppendTriangle(Indices[T], Indices[T + 1], Indices[T + 2]); // a non-manifold fold is left out

	// Edges collapsed where they change the shape least (quadric error), down to the budget. Open edges stay open
	// edges and keep their corners, so a pennant stays a pennant and a tie a strip; a remesher, which aims for even
	// triangles, folds such narrow panels away.
	FQEMSimplification Simplifier(&Mesh);
	FMeshConstraints Constraints;
	FMeshConstraintsUtil::ConstrainAllBoundariesAndSeams(Constraints, Mesh, EEdgeRefineFlags::NoFlip, EEdgeRefineFlags::NoConstraint, EEdgeRefineFlags::NoConstraint, true, false, true);
	Simplifier.SetExternalConstraints(MoveTemp(Constraints));
	Simplifier.bPreventTinyTriangles = true;
	Simplifier.SimplifyToVertexCount(MaxVertices);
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
	const int32 Drawn = Section.SoftVertices.Num(), Welded = Positions.Num();
	Simplify(Positions, Indices, Source.MaxVertices);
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
	// Bound as the Skeletal Mesh Editor binds it: also in the section's user data, which outlives a rebuild of the mesh.
	FString Error;
	if (!FSkeletalMeshClothingSystemUtilities::AssignClothingToSection(Mesh, Asset, Source.LodIndex, Source.SectionIndex, 0, &Error))
	{
		UE_LOG(LogNeDOEditor, Warning, TEXT("%s: the cloth %s did not bind to section %d: %s"), *Mesh->GetName(), *Name, Source.SectionIndex, *Error);
		return nullptr;
	}
	UE_LOG(LogNeDOEditor, Display, TEXT("%s: cloth %s, %d vertices simulated (%d drawn, %d welded), %d triangles"), *Mesh->GetName(), *Name, Positions.Num(), Drawn, Welded, Indices.Num() / 3);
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
