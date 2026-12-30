plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val ciStore = System.getenv("WAERHOUSE_STORE_FILE")

android {
    namespace = "dev.sevin.waerhouse"
    compileSdk = 35

    defaultConfig {
        applicationId = "dev.sevin.waerhouse"
        minSdk = 26
        targetSdk = 35
        versionCode = (project.findProperty("versionCode") as String?)?.toIntOrNull() ?: 10
        versionName = (project.findProperty("versionName") as String?) ?: "0.4.4"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    signingConfigs {
        if (!ciStore.isNullOrBlank()) {
            create("ciRelease") {
                storeFile = file(ciStore)
                storePassword = System.getenv("WAERHOUSE_STORE_PASSWORD")
                keyAlias = System.getenv("WAERHOUSE_KEY_ALIAS")
                keyPassword = System.getenv("WAERHOUSE_KEY_PASSWORD")
            }
        }
    }

    buildTypes {
        release {
            // CI generates a throwaway keystore and passes it through the
            // environment. A local release build falls back to the debug
            // keystore so the APK is still installable. Nothing secret is
            // committed.
            signingConfig = if (!ciStore.isNullOrBlank()) {
                signingConfigs.getByName("ciRelease")
            } else {
                signingConfigs.getByName("debug")
            }
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    testOptions {
        unitTests.isIncludeAndroidResources = true
        unitTests.isReturnDefaultValues = true
    }

    packaging {
        resources {
            excludes += "/META-INF/{AL2.0,LGPL2.1}"
        }
        jniLibs {
            useLegacyPackaging = true
        }
    }
}

// The screenshot tests use hamcrest 2.2. Espresso and JUnit still bring
// hamcrest-core and hamcrest-library 1.3, and those jars contain the same
// classes. The test APK refuses the duplicates, so the old modules stay off
// the androidTest classpath.
configurations.configureEach {
    if (name.contains("androidTest")) {
        exclude(group = "org.hamcrest", module = "hamcrest-core")
        exclude(group = "org.hamcrest", module = "hamcrest-library")
        exclude(group = "org.hamcrest", module = "hamcrest-integration")
    }
}

dependencies {
    implementation(project(":ctrl"))
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.activity:activity-ktx:1.9.3")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.webkit:webkit:1.12.1")

    testImplementation("junit:junit:4.13.2")
    testImplementation("org.robolectric:robolectric:4.14.1")
    testImplementation("androidx.test:core:1.6.1")

    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    androidTestImplementation("androidx.test:core:1.6.1")
    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("androidx.test:rules:1.6.1")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.6.1")
    androidTestImplementation("org.hamcrest:hamcrest:2.2")
}
