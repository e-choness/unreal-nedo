#pragma once

#include "ClothConfigBase.h"
#include "NeDOClothConfig.generated.h"

/**
 * Settings of a cloth solved by NeDO. A clothing asset carrying this config (and nedo.Enable 1) is simulated by NeDO;
 * everything else about it is the usual Unreal cloth: the painted Max Distance pins it and lets it stray, the physics
 * asset's bodies collide with it, the scene's wind blows it. Without NeDO the same asset runs on Chaos.
 */
UCLASS(MinimalAPI)
class UNeDOClothConfig : public UClothConfigBase
{
	GENERATED_BODY()

public:
	/** Solve this cloth with NeDO; when off, Chaos Cloth takes it. */
	UPROPERTY(EditAnywhere, Category = "NeDO")
	bool bEnabled = true;

	/** Optimizer iterations a substep. NeDO's examples use 10 to 30. */
	UPROPERTY(EditAnywhere, Category = "NeDO", meta = (ClampMin = 1, ClampMax = 60))
	int32 Iterations = 10;

	/** Substeps a second. The pretrained network was trained at 300; 120 keeps its quality at a third of the cost. */
	UPROPERTY(EditAnywhere, Category = "NeDO", meta = (ClampMin = 30, ClampMax = 600, Units = "Hz"))
	float SubstepRate = 120.f;

	/** Farther than this from every view, the cloth takes half the iterations. */
	UPROPERTY(EditAnywhere, Category = "NeDO", meta = (ClampMin = 0, Units = "cm"))
	float DetailDistance = 600.f;

	/** Farther than this from every view, the cloth rests where it is. */
	UPROPERTY(EditAnywhere, Category = "NeDO", meta = (ClampMin = 0, Units = "cm"))
	float SleepDistance = 4000.f;

	/** Mass of a square metre, kg (NeDO's density). */
	UPROPERTY(EditAnywhere, Category = "Material", meta = (ClampMin = 0.01))
	float Density = .2f;

	/** Resistance to shearing and stretching, N/m (NeDO's tri_ke, thickness included). */
	UPROPERTY(EditAnywhere, Category = "Material", meta = (ClampMin = 0.1))
	float StretchStiffness = 10.f;

	/** Resistance to a change of area, N/m (NeDO's tri_ka). */
	UPROPERTY(EditAnywhere, Category = "Material", meta = (ClampMin = 0))
	float AreaStiffness = 20.f;

	/** Resistance to folding: 0.5 * this * rest length * angle² (NeDO's edge_ke). */
	UPROPERTY(EditAnywhere, Category = "Material", meta = (ClampMin = 0))
	float BendingStiffness = .001f;

	UPROPERTY(EditAnywhere, Category = "Material", meta = (ClampMin = 0))
	float Friction = .6f;

	/** How far the cloth keeps from the bodies it rests on. */
	UPROPERTY(EditAnywhere, Category = "Collision", meta = (ClampMin = 0.05, Units = "cm"))
	float CollisionThickness = 1.f;

	UPROPERTY(EditAnywhere, Category = "Collision", meta = (ClampMin = 0))
	float ContactStiffness = 1000.f;

	/** Pressure drag of the air on the cloth's faces, as in a flat plate's drag coefficient. */
	UPROPERTY(EditAnywhere, Category = "Air", meta = (ClampMin = 0))
	float Drag = 1.f;

	/** How much of the scene's wind reaches the cloth: below 1 where it hangs sheltered, indoors; above, exposed. */
	UPROPERTY(EditAnywhere, Category = "Air", meta = (ClampMin = 0))
	float WindScale = 1.f;

	UPROPERTY(EditAnywhere, Category = "Air")
	float GravityScale = 1.f;

	/** Vertices whose painted Max Distance is at most this follow the animation exactly. */
	UPROPERTY(EditAnywhere, Category = "Animation", meta = (ClampMin = 0, Units = "cm"))
	float PinDistance = .1f;

	/** How hard a vertex is pulled back once it strays past its Max Distance, against its own inertia. */
	UPROPERTY(EditAnywhere, Category = "Animation", meta = (ClampMin = 0))
	float MaxDistanceStiffness = 1.f;

	// What the clothing asset precomputes for its solver: NeDO needs none of it (Chaos' config asks for its own).
	virtual bool NeedsSelfCollisionData() const override { return false; }
	virtual bool NeedsInverseMasses() const override { return false; }
	virtual bool NeedsNumInfluences() const override { return false; }
	virtual bool NeedsTethers() const override { return false; }
	virtual float GetSelfCollisionRadius() const override { return 0.f; }
	virtual bool TethersUseGeodesicDistance() const override { return false; }

	/** Take density, friction, collision thickness and gravity scale from the asset's Chaos config, so both solvers agree. */
	UPROPERTY(EditAnywhere, Category = "Chaos")
	bool bUseChaosConfig = false;
};
