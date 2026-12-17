#pragma once

#include "CoreMinimal.h"
#include "Templates/Function.h"

class UClothingAssetCommon;
class UPhysicsAsset;
class USkeletalMesh;

namespace NeDOCloth
{
/**
 * Makes a section of a skeletal mesh into cloth that NeDO solves: Unreal's clothing data is made from the section
 * (as the editor's "Create Clothing Data from Section" does), its Max Distance painted from MaxDistanceAt (in cm, for
 * each simulation vertex at its rest position in component space: 0 pins it), a NeDO config added beside Chaos' so
 * that Chaos can take over, and the section bound to it. Bodies, if given, are what the cloth collides with.
 */
NEDOEDITOR_API UClothingAssetCommon* Make(USkeletalMesh* Mesh, int32 LodIndex, int32 SectionIndex, UPhysicsAsset* Bodies,
	TFunctionRef<float(const FVector3f& Rest)> MaxDistanceAt, const FString& Name);
}
