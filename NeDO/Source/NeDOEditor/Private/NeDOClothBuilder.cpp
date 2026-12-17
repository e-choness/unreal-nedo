#include "NeDOClothBuilder.h"

#include "ChaosCloth/ChaosClothConfig.h"
#include "ClothingAsset.h"
#include "ClothingAssetFactory.h"
#include "Engine/SkeletalMesh.h"
#include "Modules/ModuleManager.h"
#include "NeDOClothConfig.h"
#include "PhysicsEngine/PhysicsAsset.h"
#include "PointWeightMap.h"

UClothingAssetCommon* NeDOCloth::Make(USkeletalMesh* Mesh, int32 LodIndex, int32 SectionIndex, UPhysicsAsset* Bodies,
	TFunctionRef<float(const FVector3f& Rest)> MaxDistanceAt, const FString& Name)
{
	FSkeletalMeshClothBuildParams Params;
	Params.AssetName = Name;
	Params.LodIndex = LodIndex;
	Params.SourceSection = SectionIndex;
	Params.bRemoveFromMesh = false;
	Params.PhysicsAsset = Bodies;
	UClothingAssetCommon* const Asset = Cast<UClothingAssetCommon>(GetMutableDefault<UClothingAssetFactory>()->CreateFromSkeletalMesh(Mesh, Params));
	if (!Asset) return nullptr;
	Mesh->AddClothingAsset(Asset);

	FClothPhysicalMeshData& Physical = Asset->LodData[0].PhysicalMeshData;
	FPointWeightMap& Distances = Physical.FindOrAddWeightMap(EWeightMapTargetCommon::MaxDistance);
	Distances.Values.SetNumUninitialized(Physical.Vertices.Num());
	for (int32 I = 0; I < Physical.Vertices.Num(); ++I) Distances.Values[I] = MaxDistanceAt(Physical.Vertices[I]);

	// NeDO's config, and Chaos' beside it for when NeDO is off.
	for (UClass* Class : { UNeDOClothConfig::StaticClass(), UChaosClothConfig::StaticClass() })
		if (!Asset->ClothConfigs.FindRef(Class->GetFName()))
			Asset->ClothConfigs.Add(Class->GetFName(), NewObject<UClothConfigBase>(Asset, Class, Class->GetFName(), RF_Transactional));
	Asset->BindToSkeletalMesh(Mesh, LodIndex, SectionIndex, 0);
	Asset->PostEditChange();
	Mesh->PostEditChange();
	return Asset;
}

IMPLEMENT_MODULE(FDefaultModuleImpl, NeDOEditor)
