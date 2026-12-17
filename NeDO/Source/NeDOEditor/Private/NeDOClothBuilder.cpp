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

/** The two faces of a thick panel welded into one sheet (see FSource::Thickness). */
bool Flatten(TArray<FVector3f>& Positions, TArray<uint32>& Indices, float Thickness)
{
	const int32 N = Positions.Num();
	TArray<FVector3f> Normals;
	Normals.SetNumZeroed(N);
	for (int32 T = 0; T < Indices.Num(); T += 3)
	{
		const FVector3f Face = FVector3f::CrossProduct(Positions[Indices[T + 1]] - Positions[Indices[T]], Positions[Indices[T + 2]] - Positions[Indices[T]]);
		for (int32 K = 0; K < 3; ++K) Normals[Indices[T + K]] += Face;
	}
	for (FVector3f& Normal : Normals) Normal = Normal.GetSafeNormal();

	// The facing point: the nearest one within Thickness whose side faces the other way.
	TMultiMap<FIntVector, int32> Cells;
	const auto Cell = [Thickness](const FVector3f& P) { return FIntVector(FMath::FloorToInt(P.X / Thickness), FMath::FloorToInt(P.Y / Thickness), FMath::FloorToInt(P.Z / Thickness)); };
	for (int32 V = 0; V < N; ++V) Cells.Add(Cell(Positions[V]), V);
	TArray<int32> Facing;
	Facing.Init(INDEX_NONE, N);
	for (int32 V = 0; V < N; ++V)
	{
		const FIntVector Home = Cell(Positions[V]);
		float Best = Thickness * Thickness;
		for (int32 X = -1; X <= 1; ++X) for (int32 Y = -1; Y <= 1; ++Y) for (int32 Z = -1; Z <= 1; ++Z)
		{
			const FIntVector Key = Home + FIntVector(X, Y, Z);
			for (auto It = Cells.CreateConstKeyIterator(Key); It; ++It)
			{
				const int32 W = It.Value();
				const float D = FVector3f::DistSquared(Positions[V], Positions[W]);
				if (W != V && D < Best && (Normals[V] | Normals[W]) < -.5f) { Best = D; Facing[V] = W; }
			}
		}
	}
	// Mutual pairs become one point, halfway; a point on the rim, facing nothing, stays.
	TArray<uint32> Remap;
	Remap.SetNumUninitialized(N);
	TArray<FVector3f> Sheet;
	for (int32 V = 0; V < N; ++V)
	{
		const int32 W = Facing[V];
		if (W != INDEX_NONE && W < V && Facing[W] == V) { Remap[V] = Remap[W]; continue; }
		Remap[V] = Sheet.Add(W != INDEX_NONE && Facing[W] == V ? (Positions[V] + Positions[W]) * .5f : Positions[V]);
	}
	// One face of each pair is kept. The triangles whose corners all have a facing point make up the faces, in
	// regions joined by their edges where they turn less than 60° (a rim or a tight fold parts them); the largest
	// regions are kept until each point of the sheet is covered, so that where two faces are triangulated differently
	// the sheet does not get both.
	const auto Paired = [&](int32 V) { const int32 W = Facing[V]; return W != INDEX_NONE && Facing[W] == V; };
	const int32 Triangles = Indices.Num() / 3;
	TArray<int32> Region;
	Region.Init(INDEX_NONE, Triangles);
	for (int32 T = 0; T < Triangles; ++T)
	{
		const uint32 A = Remap[Indices[T * 3]], B = Remap[Indices[T * 3 + 1]], C = Remap[Indices[T * 3 + 2]];
		if (A != B && B != C && A != C && Paired(Indices[T * 3]) && Paired(Indices[T * 3 + 1]) && Paired(Indices[T * 3 + 2])) Region[T] = T;
	}
	const auto Root = [&Region](int32 T) { while (Region[T] != T) T = Region[T] = Region[Region[T]]; return T; };
	TArray<FVector3f> FaceNormals;
	FaceNormals.SetNumUninitialized(Triangles);
	for (int32 T = 0; T < Triangles; ++T)
		FaceNormals[T] = FVector3f::CrossProduct(Positions[Indices[T * 3 + 1]] - Positions[Indices[T * 3]], Positions[Indices[T * 3 + 2]] - Positions[Indices[T * 3]]).GetSafeNormal();
	TMap<uint64, int32> EdgeOwner;
	for (int32 T = 0; T < Triangles; ++T) if (Region[T] != INDEX_NONE)
		for (int32 K = 0; K < 3; ++K)
		{
			const uint32 P = Indices[T * 3 + K], Q = Indices[T * 3 + (K + 1) % 3];
			const uint64 Edge = uint64(FMath::Min(P, Q)) << 32 | FMath::Max(P, Q);
			if (const int32* Other = EdgeOwner.Find(Edge))
			{
				const int32 A = Root(T), B = Root(*Other);
				if (A != B && (FaceNormals[T] | FaceNormals[*Other]) > .5f) Region[FMath::Max(A, B)] = FMath::Min(A, B);
			}
			else EdgeOwner.Add(Edge, T);
		}
	TMap<int32, TArray<int32>> Regions;
	for (int32 T = 0; T < Triangles; ++T) if (Region[T] != INDEX_NONE) Regions.FindOrAdd(Root(T)).Add(T);
	TArray<TArray<int32>*> BySize;
	for (auto& R : Regions) BySize.Add(&R.Value);
	BySize.Sort([](const TArray<int32>& A, const TArray<int32>& B) { return A.Num() > B.Num(); });
	TBitArray<> Covered(false, Sheet.Num()), Dropped(false, N), Drop(false, Triangles);
	for (TArray<int32>* R : BySize)
	{
		int32 Points = 0, New = 0;
		TSet<uint32> Seen;
		for (int32 T : *R) for (int32 K = 0; K < 3; ++K) { const uint32 P = Remap[Indices[T * 3 + K]]; bool bAgain; Seen.Add(P, &bAgain); if (!bAgain) { ++Points; New += !Covered[P]; } }
		const bool bKeep = New * 2 > Points;
		for (int32 T : *R)
		{
			Drop[T] = !bKeep;
			for (int32 K = 0; K < 3; ++K) { if (bKeep) Covered[Remap[Indices[T * 3 + K]]] = true; else Dropped[Indices[T * 3 + K]] = true; }
		}
	}
	// A rim triangle (one that does not collapse) goes with the face it starts from.
	for (int32 T = 0; T < Triangles; ++T) if (Region[T] == INDEX_NONE)
		for (int32 K = 0; K < 3; ++K) if (Dropped[Indices[T * 3 + K]]) Drop[T] = true;

	TSet<FIntVector> Faces;
	TArray<uint32> Kept;
	for (int32 T = 0; T < Indices.Num(); T += 3)
	{
		if (Drop[T / 3]) continue;
		uint32 C[3] = { Remap[Indices[T]], Remap[Indices[T + 1]], Remap[Indices[T + 2]] };
		if (C[0] == C[1] || C[1] == C[2] || C[0] == C[2]) continue; // across the rim
		uint32 S[3] = { C[0], C[1], C[2] };
		Algo::Sort(S);
		bool bAgain = false;
		Faces.Add(FIntVector(S[0], S[1], S[2]), &bAgain);
		if (!bAgain) Kept.Append(C, 3);
	}
	// A cord or a strap, modelled as a thin tube, has faces facing across it on every side: welded, it would be crushed
	// to a line. Such a panel keeps its faces; a few slivers where a sheet's rim was pinched are left out.
	int32 Crushed = 0;
	for (int32 T = 0; T < Kept.Num(); )
	{
		const FVector3f A = Sheet[Kept[T]], B = Sheet[Kept[T + 1]], C = Sheet[Kept[T + 2]];
		const float Longest = FMath::Max3((B - A).SizeSquared(), (C - A).SizeSquared(), (C - B).SizeSquared());
		if (FVector3f::CrossProduct(B - A, C - A).Size() * .5f < .02f * Longest) { Kept.RemoveAt(T, 3, EAllowShrinking::No); ++Crushed; }
		else T += 3;
	}
	if (Kept.IsEmpty() || Crushed * 10 > Kept.Num() / 3 + Crushed) return false;
	// Points left in no triangle are dropped.
	TArray<int32> Used;
	Used.Init(INDEX_NONE, Sheet.Num());
	Positions.Reset();
	for (uint32& I : Kept) { if (Used[I] == INDEX_NONE) Used[I] = Positions.Add(Sheet[I]); I = Used[I]; }
	Indices = MoveTemp(Kept);
	return true;
}

/** The simulation mesh NeDO is given: at most MaxVertices points, and no edge under MinEdgeLength. */
void Simplify(TArray<FVector3f>& Positions, TArray<uint32>& Indices, int32 MaxVertices, float MinEdgeLength)
{
	FDynamicMesh3 Mesh;
	for (const FVector3f& P : Positions) Mesh.AppendVertex(FVector3d(P));
	for (int32 T = 0; T < Indices.Num(); T += 3)
		Mesh.AppendTriangle(Indices[T], Indices[T + 1], Indices[T + 2]); // a non-manifold fold is left out
	const bool bBudget = MaxVertices > 0 && Positions.Num() > MaxVertices;
	bool bShort = false;
	for (int32 E : Mesh.EdgeIndicesItr())
	{
		const FIndex2i V = Mesh.GetEdgeV(E);
		bShort |= FVector3d::Dist(Mesh.GetVertex(V.A), Mesh.GetVertex(V.B)) < MinEdgeLength;
	}
	if (!bBudget && !bShort) return;

	// Edges collapsed where they change the shape least (quadric error), down to the budget. Open edges stay open
	// edges and keep their corners, so a pennant stays a pennant and a tie a strip.
	FQEMSimplification Simplifier(&Mesh);
	FMeshConstraints Constraints;
	FMeshConstraintsUtil::ConstrainAllBoundariesAndSeams(Constraints, Mesh, EEdgeRefineFlags::NoFlip, EEdgeRefineFlags::NoConstraint, EEdgeRefineFlags::NoConstraint, true, false, true);
	Simplifier.SetExternalConstraints(MoveTemp(Constraints));
	Simplifier.bPreventTinyTriangles = true;
	if (bBudget) Simplifier.SimplifyToVertexCount(MaxVertices);
	if (MinEdgeLength > 0)
	{
		// A hem's millimetre zigzag (a fringe, a rolled edge) is straightened: its outline may change by an edge.
		Simplifier.bPreserveBoundaryShape = false;
		Simplifier.SimplifyToEdgeLength(MinEdgeLength);
	}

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
	if (Source.Thickness > 0 && !Flatten(Positions, Indices, Source.Thickness))
		UE_LOG(LogNeDOEditor, Log, TEXT("%s: %s is no sheet with two faces (a cord or a strap?): its faces are kept"), *Mesh->GetName(), *Name);
	const int32 Sheet = Positions.Num();
	Simplify(Positions, Indices, Source.MaxVertices, Source.MinEdgeLength);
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
		// Unreal's winding (as ClothingMeshUtils averages them for the render mapping): a drawn point off the sheet is
		// placed along these, and the other way round it would land on the far side.
		const FVector3f N = FVector3f::CrossProduct(Positions[Indices[T + 2]] - Positions[Indices[T]], Positions[Indices[T + 1]] - Positions[Indices[T]]);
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
	UE_LOG(LogNeDOEditor, Display, TEXT("%s: cloth %s, %d vertices simulated (%d drawn, %d welded, %d in one sheet), %d triangles"), *Mesh->GetName(), *Name, Positions.Num(), Drawn, Welded, Sheet, Indices.Num() / 3);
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
