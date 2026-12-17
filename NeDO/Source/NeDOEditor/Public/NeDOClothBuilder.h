#pragma once

#include "CoreMinimal.h"
#include "Templates/Function.h"

class UClothingAssetCommon;
class UPhysicsAsset;
class USkeletalMesh;
struct FKAggregateGeom;

namespace NeDOCloth
{
/** What to make into cloth, and how. */
struct FSource
{
	int32 LodIndex = 0;
	/** The render section the cloth drives. */
	int32 SectionIndex = 0;
	/** Painted Max Distance (cm) of a simulation vertex at its rest position in component space: 0 pins it. */
	TFunction<float(const FVector3f& Rest)> MaxDistanceAt;
	/**
	 * The simulation mesh. With EdgeLength and MaxVertices 0 it is the section itself, welded. Otherwise the section is
	 * remeshed (GeometryProcessing) into even triangles of about this length, cm, and no more than MaxVertices: NeDO was
	 * trained on such meshes, and its cost follows the number of vertices. The render mesh follows the simulation mesh
	 * through Unreal's render-to-simulation mapping.
	 */
	float EdgeLength = 0;
	int32 MaxVertices = 0;
	/** Bodies the cloth collides with (see MakeBodies), or none. */
	UPhysicsAsset* Bodies = nullptr;
};

/**
 * Makes a section of a skeletal mesh into cloth that NeDO solves: Unreal clothing data (welded or remeshed simulation
 * mesh, Max Distance painted, bound to the section), a NeDO config, and Chaos' config beside it so that Chaos takes the
 * cloth wherever NeDO is off. Returns null if the section has no usable triangles.
 */
NEDOEDITOR_API UClothingAssetCommon* Make(USkeletalMesh* Mesh, const FSource& Source, const FString& Name);

/** A physics asset in the mesh's package with these shapes on the mesh's root bone (component space), for cloth to collide with. */
NEDOEDITOR_API UPhysicsAsset* MakeBodies(USkeletalMesh* Mesh, const FKAggregateGeom& Shapes);
}
