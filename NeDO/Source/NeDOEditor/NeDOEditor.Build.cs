using UnrealBuildTool;

public class NeDOEditor : ModuleRules
{
	public NeDOEditor(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		PublicDependencyModuleNames.AddRange(new[] { "Core", "CoreUObject", "Engine", "ClothingSystemRuntimeCommon", "ClothingSystemRuntimeInterface", "NeDO" });
		PrivateDependencyModuleNames.AddRange(new[] { "ChaosCloth", "DynamicMesh", "GeometryCore", "SkeletalMeshEditor", "UnrealEd" });
	}
}
