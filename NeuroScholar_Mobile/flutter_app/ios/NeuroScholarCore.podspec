Pod::Spec.new do |s|
  s.name             = 'NeuroScholarCore'
  s.version          = '1.0.0'
  s.summary          = 'ARM64 NEON Vector Retrieval C++ Core'
  s.description      = 'Offline AI study engine for iOS.'
  s.homepage         = 'https://github.com/alirabhi-ux/NeuroSymbolic-Algo-Lab'
  s.license          = { :type => 'MIT' }
  s.author           = { 'Developer' => 'dev@neuroscholar.app' }
  s.source           = { :path => '.' }
  s.source_files     = 'NativeCore/*.{h,cpp}'
  s.public_header_files = 'NativeCore/*.h'
  s.platform         = :ios, '13.0'
  s.pod_target_xcconfig = {
    'CLANG_CXX_LANGUAGE_STANDARD' => 'c++17',
    'GCC_OPTIMIZATION_LEVEL' => '3',
    'OTHER_CPLUSPLUSFLAGS' => '-O3 -ffast-math'
  }
end
